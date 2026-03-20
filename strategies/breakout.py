"""
Breakout Strategy — detects Bollinger Band squeezes and trades the breakout.

Entry logic:
  LONG:  BB squeeze ends + close > upper BB + volume spike
  SHORT: BB squeeze ends + close < lower BB + volume spike

Timeframe: 15m
Leverage: 5–10x
TP: 3.0%, SL: 1.0%
"""

import logging
import pandas as pd
from strategies.base_strategy import BaseStrategy, Signal
from indicators.technical import bollinger_bands, is_bb_squeeze, atr
from indicators.volume import volume_spike
from risk.stop_loss import StopLossManager
import config

logger = logging.getLogger(__name__)


class BreakoutStrategy(BaseStrategy):
    name = "breakout"

    def __init__(self, order_manager, risk_manager, portfolio):
        super().__init__(order_manager, risk_manager, portfolio)
        self._sl_manager = StopLossManager()
        self._cfg = config.BREAKOUT_CONFIG
        self._leverage = config.LEVERAGE_CONFIG["breakout"]

    def generate_signal(self, symbol: str, df: pd.DataFrame) -> str:
        if len(df) < 25:
            return Signal.NONE

        bb = bollinger_bands(df, self._cfg["bb_period"], self._cfg["bb_std"])
        squeeze = is_bb_squeeze(df, self._cfg["bb_period"], self._cfg["squeeze_threshold"])
        vol_spike = volume_spike(df, multiplier=self._cfg["volume_multiplier"])

        # Squeeze was active one candle ago, now broken
        was_squeezed = squeeze.iloc[-2]
        is_squeezed = squeeze.iloc[-1]
        has_volume = vol_spike.iloc[-1]

        current_close = df["close"].iloc[-1]
        upper_bb = bb["upper"].iloc[-1]
        lower_bb = bb["lower"].iloc[-1]

        if pd.isna(upper_bb) or pd.isna(lower_bb):
            return Signal.NONE

        # Breakout from squeeze
        if was_squeezed and not is_squeezed and has_volume:
            if current_close > upper_bb:
                return Signal.LONG
            if current_close < lower_bb:
                return Signal.SHORT

        return Signal.NONE

    async def on_candle(self, symbol: str, interval: str, df: pd.DataFrame):
        if symbol not in self._cfg["pairs"]:
            return

        current_price = float(df["close"].iloc[-1])

        if self.is_in_position(symbol):
            if self._sl_manager.should_trigger(symbol, current_price):
                logger.info("[%s] Stop triggered for %s @ %.4f", self.name, symbol, current_price)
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

        atr_val = atr(df).iloc[-1] if len(df) >= 14 else None

        if signal == Signal.LONG and not self.is_in_position(symbol):
            sl_price = current_price * (1 - self._cfg["stop_loss_pct"] / 100)
            quantity = self.risk_manager.calculate_position_size(
                symbol, current_price, sl_price,
                atr_value=atr_val, leverage=self._leverage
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
                    trail_pct=0.8,
                )

        elif signal == Signal.SHORT and not self.is_in_position(symbol):
            sl_price = current_price * (1 + self._cfg["stop_loss_pct"] / 100)
            quantity = self.risk_manager.calculate_position_size(
                symbol, current_price, sl_price,
                atr_value=atr_val, leverage=self._leverage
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
                    trail_pct=0.8,
                )
