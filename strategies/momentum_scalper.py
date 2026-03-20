"""
Momentum Scalper Strategy — High-frequency scalping on Binance Futures.

Entry logic:
  LONG:  RSI < oversold AND MACD crosses up AND volume spike
  SHORT: RSI > overbought AND MACD crosses down AND volume spike

Leverage: 10–20x (configured in config.py)
Timeframe: 1m–5m
TP: 1.0%, SL: 0.4%
"""

import logging
import pandas as pd
from datetime import datetime
from strategies.base_strategy import BaseStrategy, Signal
from indicators.technical import rsi, macd, atr
from indicators.volume import volume_spike
from risk.stop_loss import StopLossManager
import config

logger = logging.getLogger(__name__)


class MomentumScalper(BaseStrategy):
    name = "momentum_scalper"

    def __init__(self, order_manager, risk_manager, portfolio):
        super().__init__(order_manager, risk_manager, portfolio)
        self._sl_manager = StopLossManager()
        self._cfg = config.MOMENTUM_SCALPER_CONFIG
        self._leverage = config.LEVERAGE_CONFIG["momentum_scalper"]

    def generate_signal(self, symbol: str, df: pd.DataFrame) -> str:
        if len(df) < 30:
            return Signal.NONE

        rsi_series = rsi(df, self._cfg["rsi_period"])
        macd_df = macd(df, self._cfg["macd_fast"], self._cfg["macd_slow"], self._cfg["macd_signal"])
        vol_spike = volume_spike(df, multiplier=self._cfg["volume_multiplier"])

        last_rsi = rsi_series.iloc[-1]
        prev_macd_hist = macd_df["histogram"].iloc[-2]
        curr_macd_hist = macd_df["histogram"].iloc[-1]
        has_vol_spike = vol_spike.iloc[-1]

        if pd.isna(last_rsi) or pd.isna(curr_macd_hist):
            return Signal.NONE

        macd_cross_up = prev_macd_hist < 0 and curr_macd_hist > 0
        macd_cross_down = prev_macd_hist > 0 and curr_macd_hist < 0

        if last_rsi < self._cfg["rsi_oversold"] and macd_cross_up and has_vol_spike:
            return Signal.LONG
        if last_rsi > self._cfg["rsi_overbought"] and macd_cross_down and has_vol_spike:
            return Signal.SHORT

        return Signal.NONE

    async def on_candle(self, symbol: str, interval: str, df: pd.DataFrame):
        if symbol not in self._cfg["pairs"]:
            return

        current_price = float(df["close"].iloc[-1])

        # Check trailing stop first
        if self.is_in_position(symbol):
            if self._sl_manager.should_trigger(symbol, current_price):
                logger.info("[%s] Trailing stop triggered for %s @ %.4f", self.name, symbol, current_price)
                self.order_manager.close_futures_position(symbol, self.name)
                self.record_exit(symbol, current_price)
                self._sl_manager.remove(symbol)
                return

        try:
            if not self.risk_manager.check_can_trade():
                return
        except Exception as e:
            logger.warning("[%s] Cannot trade: %s", self.name, e)
            return

        signal = self.generate_signal(symbol, df)

        if signal == Signal.LONG and not self.is_in_position(symbol):
            sl_price = current_price * (1 - self._cfg["stop_loss_pct"] / 100)
            quantity = self.risk_manager.calculate_position_size(
                symbol, current_price, sl_price, leverage=self._leverage
            )
            if quantity <= 0:
                return

            order = self.order_manager.open_futures_long(
                symbol=symbol,
                quantity=quantity,
                strategy=self.name,
                leverage=self._leverage,
                take_profit_pct=self._cfg["take_profit_pct"],
                stop_loss_pct=self._cfg["stop_loss_pct"],
            )
            if order:
                self.record_entry(symbol, "BUY", current_price, quantity)
                self._sl_manager.register_trailing_stop(
                    symbol, "BUY", current_price,
                    initial_stop_pct=self._cfg["stop_loss_pct"],
                    trail_pct=self._cfg["stop_loss_pct"] * 0.8,
                )

        elif signal == Signal.SHORT and not self.is_in_position(symbol):
            sl_price = current_price * (1 + self._cfg["stop_loss_pct"] / 100)
            quantity = self.risk_manager.calculate_position_size(
                symbol, current_price, sl_price, leverage=self._leverage
            )
            if quantity <= 0:
                return

            order = self.order_manager.open_futures_short(
                symbol=symbol,
                quantity=quantity,
                strategy=self.name,
                leverage=self._leverage,
                take_profit_pct=self._cfg["take_profit_pct"],
                stop_loss_pct=self._cfg["stop_loss_pct"],
            )
            if order:
                self.record_entry(symbol, "SELL", current_price, quantity)
                self._sl_manager.register_trailing_stop(
                    symbol, "SELL", current_price,
                    initial_stop_pct=self._cfg["stop_loss_pct"],
                    trail_pct=self._cfg["stop_loss_pct"] * 0.8,
                )
