"""
Dynamic stop-loss and trailing stop management.
"""

import logging
from typing import Optional, Dict
from dataclasses import dataclass
import pandas as pd
from indicators.technical import atr

logger = logging.getLogger(__name__)


@dataclass
class TrailingStop:
    symbol: str
    side: str          # BUY (long) or SELL (short)
    entry_price: float
    current_stop: float
    trail_pct: float   # Move stop up by this % when price moves favorably
    activated: bool = False


class StopLossManager:
    """
    Manages trailing stops for open positions.
    Call update() on each new candle close to adjust stop levels.
    """

    def __init__(self):
        self._trailing_stops: Dict[str, TrailingStop] = {}

    def register_trailing_stop(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        initial_stop_pct: float,
        trail_pct: float,
    ) -> float:
        """Register a new trailing stop and return the initial stop price."""
        if side == "BUY":
            initial_stop = entry_price * (1 - initial_stop_pct / 100)
        else:
            initial_stop = entry_price * (1 + initial_stop_pct / 100)

        self._trailing_stops[symbol] = TrailingStop(
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            current_stop=initial_stop,
            trail_pct=trail_pct,
        )
        logger.info("Trailing stop registered: %s %s entry=%.4f stop=%.4f trail=%.1f%%",
                   side, symbol, entry_price, initial_stop, trail_pct)
        return initial_stop

    def update(self, symbol: str, current_price: float) -> Optional[float]:
        """
        Update trailing stop for price movement.
        Returns the new stop price if it changed, None otherwise.
        Returns the stop price with a special flag if it should trigger.
        """
        ts = self._trailing_stops.get(symbol)
        if not ts:
            return None

        new_stop = ts.current_stop
        if ts.side == "BUY":
            # Long: trail stop up when price rises
            candidate_stop = current_price * (1 - ts.trail_pct / 100)
            if candidate_stop > ts.current_stop:
                new_stop = candidate_stop
        else:
            # Short: trail stop down when price falls
            candidate_stop = current_price * (1 + ts.trail_pct / 100)
            if candidate_stop < ts.current_stop:
                new_stop = candidate_stop

        if new_stop != ts.current_stop:
            logger.debug("Trailing stop moved: %s %.4f → %.4f", symbol, ts.current_stop, new_stop)
            ts.current_stop = new_stop
            return new_stop

        return None

    def should_trigger(self, symbol: str, current_price: float) -> bool:
        """Check if trailing stop should be triggered at current price."""
        ts = self._trailing_stops.get(symbol)
        if not ts:
            return False
        if ts.side == "BUY":
            return current_price <= ts.current_stop
        else:
            return current_price >= ts.current_stop

    def remove(self, symbol: str):
        self._trailing_stops.pop(symbol, None)

    def get_stop(self, symbol: str) -> Optional[float]:
        ts = self._trailing_stops.get(symbol)
        return ts.current_stop if ts else None

    @staticmethod
    def calculate_atr_stop(
        df: pd.DataFrame,
        entry_price: float,
        side: str,
        atr_period: int = 14,
        atr_multiplier: float = 1.5,
    ) -> float:
        """Calculate stop-loss price based on ATR volatility."""
        from indicators.technical import atr as calc_atr
        atr_series = calc_atr(df, atr_period)
        current_atr = atr_series.iloc[-1]
        if pd.isna(current_atr):
            current_atr = entry_price * 0.005  # Fallback: 0.5% of price

        stop_distance = current_atr * atr_multiplier
        if side == "BUY":
            return entry_price - stop_distance
        else:
            return entry_price + stop_distance
