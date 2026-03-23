"""
Multi-Timeframe Confluence Scorer.

Checks whether signals on shorter timeframes are confirmed by higher timeframes.
A trade is only taken when multiple timeframes agree (confluence score >= 2).

Score:
  0 — no timeframes agree
  1 — one timeframe confirms
  2 — two timeframes confirm  (minimum to trade)
  3 — all three confirm       (maximum size)
"""

import pandas as pd
from typing import Dict, Optional
from indicators.technical import ema, macd, rsi


def _bias(df: pd.DataFrame) -> Optional[str]:
    """
    Determine directional bias for a single timeframe.
    Returns "LONG", "SHORT", or None if unclear.
    """
    if len(df) < 50:
        return None

    close = df["close"]
    ema9 = ema(df, 9).iloc[-1]
    ema21 = ema(df, 21).iloc[-1]
    ema50 = ema(df, 50).iloc[-1]
    current_close = float(close.iloc[-1])

    if pd.isna(ema9) or pd.isna(ema21) or pd.isna(ema50):
        return None

    # Bullish: price above all EMAs and fast EMA above slow EMA
    if current_close > ema50 and ema9 > ema21:
        return "LONG"
    # Bearish: price below all EMAs and fast EMA below slow EMA
    if current_close < ema50 and ema9 < ema21:
        return "SHORT"
    return None


class MTFConfluence:
    """
    Maintains candle buffers for multiple timeframes per symbol
    and computes a directional confluence score on demand.

    Typical setup:
      execution_tf = "1m"   (where scalper fires)
      setup_tf     = "15m"  (intermediate confirmation)
      trend_tf     = "1h"   (trend direction filter)
    """

    def __init__(self):
        # {symbol: {interval: pd.DataFrame}}
        self._buffers: Dict[str, Dict[str, pd.DataFrame]] = {}

    def update(self, symbol: str, interval: str, df: pd.DataFrame):
        """Update candle buffer for symbol/interval."""
        if symbol not in self._buffers:
            self._buffers[symbol] = {}
        self._buffers[symbol][interval] = df

    def score(self, symbol: str, direction: str, timeframes=("1m", "15m", "1h")) -> int:
        """
        Return confluence score (0–len(timeframes)) for a given direction.
        Only counts timeframes for which we have data.
        """
        symbol_data = self._buffers.get(symbol, {})
        count = 0
        for tf in timeframes:
            df = symbol_data.get(tf)
            if df is None:
                continue
            bias = _bias(df)
            if bias == direction:
                count += 1
        return count

    def get_size_multiplier(self, symbol: str, direction: str) -> float:
        """
        Returns position size multiplier based on confluence:
          score 0 or 1 → 0.0 (don't trade)
          score 2      → 0.75 (normal size)
          score 3      → 1.25 (larger size for strong confluence)
        """
        s = self.score(symbol, direction)
        if s < 2:
            return 0.0
        if s == 2:
            return 0.75
        return 1.25

    def should_trade(self, symbol: str, direction: str, min_score: int = 2) -> bool:
        """Returns True if confluence score meets minimum threshold."""
        return self.score(symbol, direction) >= min_score
