"""
Power Law Strategy — Outlier Hunter.

Rooted in the theory of self-organized criticality: financial markets exhibit
power-law distributed returns (1/x^1.5), meaning average returns are DOMINATED
by rare, extreme outliers ("black swan profits").

Core philosophy:
  - Ignore "average" performance — the average is meaningless in power-law systems
  - STAY IN THE GAME through many small, capped losses
  - Let WINNERS RUN with NO upside cap (the long tail is where life-changing returns live)
  - Win rate is irrelevant — a 10% win rate can massively outperform a 70% win rate
    if the top 6% of winning trades return 100x+

Asymmetric Risk:
  Downside:  strictly capped at a tight stop-loss (e.g. -0.5% per trade)
  Upside:    uncapped — no take-profit target, only trailing stop

Persistence Factor:
  In a power-law system, the expected value of a trade is:
    E[X] = p_win × E[Win | Win] - p_loss × fixed_loss
  Because E[Win | Win] can be 10–100x the fixed_loss, even a 5–10% win rate
  produces positive expected value.

Comparison toggle: USE_POWER_LAW_STRATEGY in config.py
"""

import logging
import pandas as pd
from typing import Optional
from strategies.base_strategy import BaseStrategy, Signal
from indicators.technical import rsi, macd, atr, bollinger_bands
from indicators.volume import volume_spike, relative_volume
from risk.stop_loss import StopLossManager
import config

logger = logging.getLogger(__name__)


class PowerLawStrategy(BaseStrategy):
    """
    Outlier-hunting strategy designed for power-law distributed markets.

    Entry: Wide net — enters on multiple loosely-filtered signals
    Exit:  Trailing stop only. Never takes profit early. Rides winners to max.
    Size:  Tiny fixed risk per trade (0.3–0.5% of equity) — many small bets
    Goal:  99% of trades break even or lose small. The 1% must be HUGE.
    """

    name = "power_law"

    # Tight stop: cap downside at exactly this %
    STOP_LOSS_PCT = 0.5

    # Trail stop tightens as profit grows (lock in gains)
    TRAIL_STAGES = [
        (2.0, 1.5),   # Once +2% profit → trail at 1.5% below peak
        (5.0, 2.5),   # Once +5% profit → trail at 2.5% below peak
        (10.0, 4.0),  # Once +10% profit → trail at 4.0% below peak
        (20.0, 6.0),  # Once +20% → 6% trail (let it breathe)
    ]

    def __init__(self, order_manager, risk_manager, portfolio):
        super().__init__(order_manager, risk_manager, portfolio)
        self._sl_manager = StopLossManager()
        self._peak_prices: dict = {}    # symbol -> peak price since entry
        self._entry_prices: dict = {}   # symbol -> entry price
        self._leverage = config.LEVERAGE_CONFIG.get("power_law", 5)
        self._pairs = config.FUTURES_PAIRS

    def generate_signal(self, symbol: str, df: pd.DataFrame) -> str:
        """
        Wide-net signal: enters on any reasonable setup.
        The EDGE comes from letting winners run, NOT from precision entry.
        Accepts: RSI extremes, MACD crossovers, volume spikes, BB breakouts.
        """
        if len(df) < 30:
            return Signal.NONE

        rsi_s = rsi(df, 14)
        macd_df = macd(df, 12, 26, 9)
        vol_spike = volume_spike(df, multiplier=1.3)  # Lower bar than normal strategies
        bb = bollinger_bands(df, 20, 2.0)
        close = df["close"]

        last_rsi = rsi_s.iloc[-1]
        macd_hist = macd_df["histogram"].iloc[-1]
        prev_hist = macd_df["histogram"].iloc[-2]
        has_vol = vol_spike.iloc[-1]
        rel_vol = relative_volume(df, 20).iloc[-1]
        price = float(close.iloc[-1])
        upper_bb = float(bb["upper"].iloc[-1])
        lower_bb = float(bb["lower"].iloc[-1])

        if pd.isna(last_rsi) or pd.isna(macd_hist):
            return Signal.NONE

        long_signals = 0
        short_signals = 0

        # RSI signals
        if last_rsi < 40:
            long_signals += 1
        if last_rsi > 60:
            short_signals += 1

        # MACD crossover
        if prev_hist < 0 < macd_hist:
            long_signals += 1
        if prev_hist > 0 > macd_hist:
            short_signals += 1

        # Volume confirmation
        if has_vol or rel_vol > 1.3:
            if long_signals > 0:
                long_signals += 1
            if short_signals > 0:
                short_signals += 1

        # BB position (breakout)
        if price > upper_bb * 0.998:
            long_signals += 1  # Momentum breakout
        if price < lower_bb * 1.002:
            short_signals += 1

        # Only need 2 signals to enter (wide net by design)
        if long_signals >= 2:
            return Signal.LONG
        if short_signals >= 2:
            return Signal.SHORT

        return Signal.NONE

    def _get_current_trail_pct(self, symbol: str, current_price: float) -> float:
        """
        Dynamic trailing stop: tightens as profit grows to lock in gains,
        but stays wide enough to survive volatility during a runaway move.
        """
        entry = self._entry_prices.get(symbol)
        pos = self._open_positions.get(symbol)
        if not entry or not pos:
            return self.STOP_LOSS_PCT

        if pos["side"] == "BUY":
            profit_pct = (current_price - entry) / entry * 100
        else:
            profit_pct = (entry - current_price) / entry * 100

        # Find applicable trail stage
        trail_pct = self.STOP_LOSS_PCT  # Default = same as stop
        for profit_threshold, trail in self.TRAIL_STAGES:
            if profit_pct >= profit_threshold:
                trail_pct = trail

        return trail_pct

    async def on_candle(self, symbol: str, interval: str, df: pd.DataFrame):
        if symbol not in self._pairs:
            return

        current_price = float(df["close"].iloc[-1])

        # Update peak price for active position
        if self.is_in_position(symbol):
            pos = self._open_positions[symbol]
            if symbol not in self._peak_prices:
                self._peak_prices[symbol] = current_price

            if pos["side"] == "BUY":
                self._peak_prices[symbol] = max(self._peak_prices[symbol], current_price)
            else:
                self._peak_prices[symbol] = min(self._peak_prices[symbol], current_price)

            # Dynamic trailing stop
            trail_pct = self._get_current_trail_pct(symbol, current_price)
            peak = self._peak_prices[symbol]

            if pos["side"] == "BUY":
                trail_stop = peak * (1 - trail_pct / 100)
                if current_price <= trail_stop:
                    logger.info("[power_law] Trail stop hit %s @ %.4f (peak=%.4f trail=%.1f%%)",
                               symbol, current_price, peak, trail_pct)
                    self.order_manager.close_futures_position(symbol, self.name)
                    self.record_exit(symbol, current_price)
                    self._peak_prices.pop(symbol, None)
                    self._entry_prices.pop(symbol, None)
                    return
            else:
                trail_stop = peak * (1 + trail_pct / 100)
                if current_price >= trail_stop:
                    logger.info("[power_law] Trail stop hit %s @ %.4f (peak=%.4f trail=%.1f%%)",
                               symbol, current_price, peak, trail_pct)
                    self.order_manager.close_futures_position(symbol, self.name)
                    self.record_exit(symbol, current_price)
                    self._peak_prices.pop(symbol, None)
                    self._entry_prices.pop(symbol, None)
                    return

        try:
            if not self.risk_manager.check_can_trade():
                return
        except Exception:
            return

        signal = self.generate_signal(symbol, df)

        if signal == Signal.LONG and not self.is_in_position(symbol):
            sl_price = current_price * (1 - self.STOP_LOSS_PCT / 100)
            # Power law: tiny risk per trade — expect most to lose small
            quantity = self.risk_manager.calculate_position_size(
                symbol, current_price, sl_price, leverage=self._leverage
            )
            # Cap at 0.5% risk regardless of Kelly
            max_risk_usdt = self.portfolio.get_total_equity() * 0.005
            quantity = min(quantity, max_risk_usdt / current_price)

            if quantity <= 0:
                return
            order = self.order_manager.open_futures_long(
                symbol=symbol, quantity=quantity, strategy=self.name,
                leverage=self._leverage,
                stop_loss_pct=self.STOP_LOSS_PCT,
                # NO take_profit_pct — let winners run uncapped
            )
            if order:
                self.record_entry(symbol, "BUY", current_price, quantity)
                self._entry_prices[symbol] = current_price
                self._peak_prices[symbol] = current_price

        elif signal == Signal.SHORT and not self.is_in_position(symbol):
            sl_price = current_price * (1 + self.STOP_LOSS_PCT / 100)
            quantity = self.risk_manager.calculate_position_size(
                symbol, current_price, sl_price, leverage=self._leverage
            )
            max_risk_usdt = self.portfolio.get_total_equity() * 0.005
            quantity = min(quantity, max_risk_usdt / current_price)

            if quantity <= 0:
                return
            order = self.order_manager.open_futures_short(
                symbol=symbol, quantity=quantity, strategy=self.name,
                leverage=self._leverage,
                stop_loss_pct=self.STOP_LOSS_PCT,
            )
            if order:
                self.record_entry(symbol, "SELL", current_price, quantity)
                self._entry_prices[symbol] = current_price
                self._peak_prices[symbol] = current_price
