"""
Technical indicators: RSI, MACD, EMA, Bollinger Bands, ATR.
All functions accept a pandas DataFrame with OHLCV columns and return Series.
"""

import pandas as pd
import numpy as np


def rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Relative Strength Index."""
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(
    df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    """MACD line, signal line, and histogram."""
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return pd.DataFrame({
        "macd": macd_line,
        "signal": signal_line,
        "histogram": histogram,
    }, index=df.index)


def ema(df: pd.DataFrame, period: int) -> pd.Series:
    """Exponential Moving Average."""
    return df["close"].ewm(span=period, adjust=False).mean()


def sma(df: pd.DataFrame, period: int) -> pd.Series:
    """Simple Moving Average."""
    return df["close"].rolling(window=period).mean()


def bollinger_bands(
    df: pd.DataFrame, period: int = 20, std: float = 2.0
) -> pd.DataFrame:
    """Bollinger Bands: upper, middle (SMA), lower."""
    middle = df["close"].rolling(window=period).mean()
    std_dev = df["close"].rolling(window=period).std()
    upper = middle + std * std_dev
    lower = middle - std * std_dev
    width = (upper - lower) / middle  # Normalized band width
    return pd.DataFrame({
        "upper": upper,
        "middle": middle,
        "lower": lower,
        "width": width,
    }, index=df.index)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range — measures volatility."""
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return true_range.ewm(com=period - 1, min_periods=period).mean()


def stochastic(df: pd.DataFrame, k_period: int = 14, d_period: int = 3) -> pd.DataFrame:
    """Stochastic Oscillator %K and %D."""
    lowest_low = df["low"].rolling(window=k_period).min()
    highest_high = df["high"].rolling(window=k_period).max()
    k = 100 * (df["close"] - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
    d = k.rolling(window=d_period).mean()
    return pd.DataFrame({"k": k, "d": d}, index=df.index)


def is_bb_squeeze(df: pd.DataFrame, period: int = 20, threshold: float = 0.02) -> pd.Series:
    """Returns True where Bollinger Band width is below threshold (consolidation)."""
    bb = bollinger_bands(df, period)
    return bb["width"] < threshold


def rsi_divergence(df: pd.DataFrame, rsi_series: pd.Series, lookback: int = 5) -> pd.Series:
    """
    Detect bullish RSI divergence: price makes lower low but RSI makes higher low.
    Returns 1 for bullish divergence, -1 for bearish, 0 for none.
    """
    signals = pd.Series(0, index=df.index)
    for i in range(lookback, len(df)):
        price_window = df["close"].iloc[i - lookback:i + 1]
        rsi_window = rsi_series.iloc[i - lookback:i + 1]
        if pd.isna(rsi_window).any():
            continue
        # Bullish divergence: price lower low, RSI higher low
        if price_window.iloc[-1] < price_window.min() and rsi_window.iloc[-1] > rsi_window.min():
            signals.iloc[i] = 1
        # Bearish divergence: price higher high, RSI lower high
        elif price_window.iloc[-1] > price_window.max() and rsi_window.iloc[-1] < rsi_window.max():
            signals.iloc[i] = -1
    return signals
