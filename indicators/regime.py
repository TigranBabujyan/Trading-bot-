"""
Market Regime Detector — classifies market as Trending, Ranging, or Volatile.

Uses ADX (Average Directional Index) + ATR volatility ratio.
Regime determines which strategies are activated in main.py.

Regimes:
  TRENDING  — ADX > 25: activate Momentum Scalper + Trend Follower
  RANGING   — ADX < 20: activate Grid Bot + Funding Rate Arb
  VOLATILE  — ATR spike > 2x rolling average: reduce all position sizes 50%
"""

import pandas as pd
import numpy as np
from enum import Enum
from indicators.technical import atr


class Regime(str, Enum):
    TRENDING = "TRENDING"
    RANGING = "RANGING"
    VOLATILE = "VOLATILE"


def adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Average Directional Index — measures trend strength (not direction).
    Returns DataFrame with columns: adx, plus_di, minus_di.
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # True Range
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)

    # Directional movement
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)

    # Smoothed TR and DM
    atr_s = tr.ewm(com=period - 1, min_periods=period).mean()
    plus_di = 100 * plus_dm.ewm(com=period - 1, min_periods=period).mean() / atr_s.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(com=period - 1, min_periods=period).mean() / atr_s.replace(0, np.nan)

    # DX and ADX
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_line = dx.ewm(com=period - 1, min_periods=period).mean()

    return pd.DataFrame({"adx": adx_line, "plus_di": plus_di, "minus_di": minus_di}, index=df.index)


def detect_regime(
    df: pd.DataFrame,
    adx_period: int = 14,
    adx_trend_threshold: float = 25.0,
    adx_range_threshold: float = 20.0,
    atr_period: int = 14,
    atr_spike_multiplier: float = 2.0,
) -> Regime:
    """
    Classify current market regime from OHLCV data.

    Returns:
      Regime.TRENDING  — strong directional move
      Regime.RANGING   — sideways/consolidating
      Regime.VOLATILE  — ATR spike, high uncertainty
    """
    if len(df) < adx_period * 2:
        return Regime.RANGING  # Default when insufficient data

    adx_df = adx(df, adx_period)
    current_adx = adx_df["adx"].iloc[-1]

    atr_series = atr(df, atr_period)
    current_atr = atr_series.iloc[-1]
    avg_atr = atr_series.iloc[-atr_period * 2:-1].mean()

    # Volatile regime takes priority: sudden ATR spike
    if not pd.isna(current_atr) and not pd.isna(avg_atr) and avg_atr > 0:
        if current_atr > avg_atr * atr_spike_multiplier:
            return Regime.VOLATILE

    if pd.isna(current_adx):
        return Regime.RANGING

    if current_adx >= adx_trend_threshold:
        return Regime.TRENDING
    elif current_adx <= adx_range_threshold:
        return Regime.RANGING
    else:
        # Transitional zone: use ATR direction as tiebreaker
        return Regime.RANGING


# Strategies active per regime
REGIME_STRATEGIES = {
    Regime.TRENDING: {"momentum_scalper", "trend_follower", "funding_rate_arb"},
    Regime.RANGING: {"grid_bot", "funding_rate_arb"},
    Regime.VOLATILE: {"funding_rate_arb"},  # Only delta-neutral in volatile
}

# Position size multiplier per regime
REGIME_SIZE_MULTIPLIER = {
    Regime.TRENDING: 1.0,
    Regime.RANGING: 0.8,
    Regime.VOLATILE: 0.5,  # Half size in volatile conditions
}
