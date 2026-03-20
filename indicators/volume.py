"""
Volume indicators: OBV, VWAP, volume moving average, and volume spike detection.
"""

import pandas as pd
import numpy as np


def obv(df: pd.DataFrame) -> pd.Series:
    """On-Balance Volume — cumulative volume driven by price direction."""
    direction = df["close"].diff().apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
    return (direction * df["volume"]).cumsum()


def vwap(df: pd.DataFrame) -> pd.Series:
    """
    Volume Weighted Average Price.
    Note: True intraday VWAP resets each session. This is a rolling approximation.
    """
    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    cumulative_tp_vol = (typical_price * df["volume"]).cumsum()
    cumulative_vol = df["volume"].cumsum()
    return cumulative_tp_vol / cumulative_vol.replace(0, np.nan)


def volume_sma(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Simple moving average of volume."""
    return df["volume"].rolling(window=period).mean()


def volume_spike(df: pd.DataFrame, period: int = 20, multiplier: float = 2.0) -> pd.Series:
    """
    Returns True where current volume is `multiplier` times the average.
    Useful for confirming breakouts.
    """
    avg_vol = volume_sma(df, period)
    return df["volume"] >= avg_vol * multiplier


def relative_volume(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Current volume relative to the rolling average (ratio)."""
    avg_vol = volume_sma(df, period)
    return df["volume"] / avg_vol.replace(0, np.nan)


def money_flow_index(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Money Flow Index — RSI of money flow (price × volume)."""
    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    raw_money_flow = typical_price * df["volume"]

    positive_flow = pd.Series(0.0, index=df.index)
    negative_flow = pd.Series(0.0, index=df.index)

    tp_diff = typical_price.diff()
    positive_flow[tp_diff > 0] = raw_money_flow[tp_diff > 0]
    negative_flow[tp_diff < 0] = raw_money_flow[tp_diff < 0]

    pos_sum = positive_flow.rolling(window=period).sum()
    neg_sum = negative_flow.rolling(window=period).sum()

    mfr = pos_sum / neg_sum.replace(0, np.nan)
    return 100 - (100 / (1 + mfr))
