"""
Trend Follower Strategy — EMA crossover + MACD on 1h candles.

Entry logic:
  LONG:  EMA9 crosses above EMA21 AND price > EMA200 AND MACD histogram positive
  SHORT: EMA9 crosses below EMA21 AND price < EMA200 AND MACD histogram negative

Exit: trailing stop or EMA9 crosses back

Timeframe: 1h
Leverage: 5–10x
TP: 5.0%, SL: 1.5%
"""

import logging
import pandas as pd
from strategies.base_strategy import BaseStrategy, Signal
from indicators.technical import ema, macd, atr
from risk.stop_loss import StopLossManager
import config

logger = logging.getLogger(__name__)


class TrendFollower(BaseStrategy):
    name = "trend_follower"

    def __init__(self, order_manager, risk_manager, portfolio):
        super().__init__(order_manager, risk_manager, portfolio)
        self._sl_manager = StopLossManager()
        self._cfg = config.TREND_FOLLOWER_CONFIG
        self._leverage = config.LEVERAGE_CONFIG["trend_follower"]

    def generate_signal(self, symbol: str, df: pd.DataFrame) -> str:
        if len(df) < self._cfg["ema_trend_filter"] + 5:
            return Signal.NONE

        ema_fast = ema(df, self._cfg["ema_fast"])
        ema_slow = ema(df, self._cfg["ema_slow"])
        ema_trend = ema(df, self._cfg["ema_trend_filter"])
        macd_df = macd(df, self._cfg["macd_fast"], self._cfg["macd_slow"], self._cfg["macd_signal"])

        prev_fast = ema_fast.iloc[-2]
        curr_fast = ema_fast.iloc[-1]
        prev_slow = ema_slow.iloc[-2]
        curr_slow = ema_slow.iloc[-1]
        trend_filter = ema_trend.iloc[-1]
        current_close = df["close"].iloc[-1]
        macd_hist = macd_df["histogram"].iloc[-1]

        if any(pd.isna(x) for x in [prev_fast, curr_fast, prev_slow, curr_slow, trend_filter]):
            return Signal.NONE

        ema_cross_up = prev_fast < prev_slow and curr_fast > curr_slow
        ema_cross_down = prev_fast > prev_slow and curr_fast < curr_slow

        if ema_cross_up and current_close > trend_filter and macd_hist > 0:
            return Signal.LONG
        if ema_cross_down and current_close < trend_filter and macd_hist < 0:
            return Signal.SHORT

        return Signal.NONE

    def _should_exit_long(self, df: pd.DataFrame) -> bool:
        """Exit long if EMA fast crosses back below slow."""
        ema_fast = ema(df, self._cfg["ema_fast"])
        ema_slow = ema(df, self._cfg["ema_slow"])
        return ema_fast.iloc[-1] < ema_slow.iloc[-1] and ema_fast.iloc[-2] > ema_slow.iloc[-2]

    def _should_exit_short(self, df: pd.DataFrame) -> bool:
        ema_fast = ema(df, self._cfg["ema_fast"])
        ema_slow = ema(df, self._cfg["ema_slow"])
        return ema_fast.iloc[-1] > ema_slow.iloc[-1] and ema_fast.iloc[-2] < ema_slow.iloc[-2]

    async def on_candle(self, symbol: str, interval: str, df: pd.DataFrame):
        if symbol not in self._cfg["pairs"]:
            return

        current_price = float(df["close"].iloc[-1])

        if self.is_in_position(symbol):
            pos = self._open_positions[symbol]
            # Trailing stop check
            if self._sl_manager.should_trigger(symbol, current_price):
                logger.info("[%s] Trailing stop hit for %s @ %.4f", self.name, symbol, current_price)
                self.order_manager.close_futures_position(symbol, self.name)
                self.record_exit(symbol, current_price)
                self._sl_manager.remove(symbol)
                return
            # EMA cross exit
            if pos["side"] == "BUY" and self._should_exit_long(df):
                logger.info("[%s] EMA cross exit LONG %s @ %.4f", self.name, symbol, current_price)
                self.order_manager.close_futures_position(symbol, self.name)
                self.record_exit(symbol, current_price)
                self._sl_manager.remove(symbol)
                return
            if pos["side"] == "SELL" and self._should_exit_short(df):
                logger.info("[%s] EMA cross exit SHORT %s @ %.4f", self.name, symbol, current_price)
                self.order_manager.close_futures_position(symbol, self.name)
                self.record_exit(symbol, current_price)
                self._sl_manager.remove(symbol)
                return
            # Update trailing stop
            self._sl_manager.update(symbol, current_price)

        try:
            if not self.risk_manager.check_can_trade():
                return
        except Exception as e:
            logger.warning("[%s] Cannot trade: %s", self.name, e)
            return

        signal = self.generate_signal(symbol, df)
        atr_val = atr(df).iloc[-1] if len(df) >= 14 else None

        if signal == Signal.LONG and not self.is_in_position(symbol):
            sl_price = current_price * (1 - self._cfg["stop_loss_pct"] / 100)
            quantity = self.risk_manager.calculate_position_size(
                symbol, current_price, sl_price, atr_value=atr_val, leverage=self._leverage
            )
            if quantity <= 0:
                return
            order = self.order_manager.open_futures_long(
                symbol=symbol, quantity=quantity, strategy=self.name,
                leverage=self._leverage,
                take_profit_pct=self._cfg["take_profit_pct"],
                stop_loss_pct=self._cfg["stop_loss_pct"],
            )
            if order:
                self.record_entry(symbol, "BUY", current_price, quantity)
                self._sl_manager.register_trailing_stop(
                    symbol, "BUY", current_price,
                    initial_stop_pct=self._cfg["stop_loss_pct"],
                    trail_pct=self._cfg["trailing_stop_pct"],
                )

        elif signal == Signal.SHORT and not self.is_in_position(symbol):
            sl_price = current_price * (1 + self._cfg["stop_loss_pct"] / 100)
            quantity = self.risk_manager.calculate_position_size(
                symbol, current_price, sl_price, atr_value=atr_val, leverage=self._leverage
            )
            if quantity <= 0:
                return
            order = self.order_manager.open_futures_short(
                symbol=symbol, quantity=quantity, strategy=self.name,
                leverage=self._leverage,
                take_profit_pct=self._cfg["take_profit_pct"],
                stop_loss_pct=self._cfg["stop_loss_pct"],
            )
            if order:
                self.record_entry(symbol, "SELL", current_price, quantity)
                self._sl_manager.register_trailing_stop(
                    symbol, "SELL", current_price,
                    initial_stop_pct=self._cfg["stop_loss_pct"],
                    trail_pct=self._cfg["trailing_stop_pct"],
                )
