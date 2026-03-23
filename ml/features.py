"""
Feature engineering for the LSTM+XGBoost hybrid ML model.

Input: raw OHLCV DataFrame
Output: normalized feature matrix ready for model training/inference

Features (26 total):
  Technical:  RSI, MACD, MACD hist, BB width, BB position, ATR%, EMA9, EMA21 slope
  Volume:     OBV slope, Relative volume, MFI
  Regime:     ADX, +DI, -DI
  Sentiment:  Fear & Greed score (optional, filled with 50 if unavailable)
  Price:      Returns (1, 3, 5, 10 candles), high-low range, open-close range
  Time:       Hour of day, day of week (sine/cosine encoded)
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple
from indicators.technical import rsi, macd, ema, bollinger_bands, atr
from indicators.volume import obv, relative_volume, money_flow_index
from indicators.regime import adx

FEATURE_NAMES = [
    "rsi", "macd_line", "macd_hist", "bb_width", "bb_pos",
    "atr_pct", "ema9_slope", "ema21_slope",
    "obv_slope", "rel_volume", "mfi",
    "adx_val", "plus_di", "minus_di",
    "ret_1", "ret_3", "ret_5", "ret_10",
    "hl_range_pct", "oc_range_pct",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "sentiment",
]

SEQUENCE_LEN = 60  # Number of candles fed into LSTM


def build_features(df: pd.DataFrame, sentiment_score: float = 50.0) -> pd.DataFrame:
    """
    Compute all features from OHLCV data.

    Returns a DataFrame with one row per candle (NaN rows for warmup period dropped).
    """
    feat = pd.DataFrame(index=df.index)

    # Technical indicators
    feat["rsi"] = rsi(df, 14)
    macd_df = macd(df, 12, 26, 9)
    feat["macd_line"] = macd_df["macd"]
    feat["macd_hist"] = macd_df["histogram"]
    bb = bollinger_bands(df, 20, 2.0)
    feat["bb_width"] = bb["width"]
    feat["bb_pos"] = (df["close"] - bb["lower"]) / (bb["upper"] - bb["lower"] + 1e-10)

    atr_series = atr(df, 14)
    feat["atr_pct"] = atr_series / df["close"]

    ema9 = ema(df, 9)
    ema21 = ema(df, 21)
    feat["ema9_slope"] = ema9.pct_change(3)
    feat["ema21_slope"] = ema21.pct_change(3)

    # Volume
    obv_series = obv(df)
    feat["obv_slope"] = obv_series.pct_change(5)
    feat["rel_volume"] = relative_volume(df, 20)
    feat["mfi"] = money_flow_index(df, 14)

    # Regime
    adx_df = adx(df, 14)
    feat["adx_val"] = adx_df["adx"]
    feat["plus_di"] = adx_df["plus_di"]
    feat["minus_di"] = adx_df["minus_di"]

    # Price-based returns
    close = df["close"]
    for n in [1, 3, 5, 10]:
        feat[f"ret_{n}"] = close.pct_change(n)

    feat["hl_range_pct"] = (df["high"] - df["low"]) / df["close"]
    feat["oc_range_pct"] = (df["close"] - df["open"]) / df["open"]

    # Time encoding (circular)
    if hasattr(df.index, "hour"):
        feat["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
        feat["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
        feat["dow_sin"] = np.sin(2 * np.pi * df.index.dayofweek / 7)
        feat["dow_cos"] = np.cos(2 * np.pi * df.index.dayofweek / 7)
    else:
        feat["hour_sin"] = 0.0
        feat["hour_cos"] = 1.0
        feat["dow_sin"] = 0.0
        feat["dow_cos"] = 1.0

    feat["sentiment"] = (sentiment_score - 50) / 50  # Normalize to -1..+1

    feat = feat.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return feat[FEATURE_NAMES]


def create_sequences(features: pd.DataFrame, labels: pd.Series, seq_len: int = SEQUENCE_LEN) -> Tuple:
    """
    Build LSTM-compatible 3D sequences: (samples, seq_len, n_features).
    Also returns a 2D matrix for XGBoost: (samples, seq_len * n_features).
    """
    X_seq, X_flat, y = [], [], []
    arr = features.values
    lab = labels.values

    for i in range(seq_len, len(arr)):
        window = arr[i - seq_len:i]
        X_seq.append(window)
        X_flat.append(window.flatten())
        y.append(lab[i])

    return np.array(X_seq), np.array(X_flat), np.array(y)


def create_labels(df: pd.DataFrame, forward_candles: int = 5, min_move_pct: float = 0.003) -> pd.Series:
    """
    Create binary labels for supervised learning.

    Labels:
      1  = price rises >= min_move_pct in next forward_candles candles (LONG opportunity)
      -1 = price falls >= min_move_pct (SHORT opportunity)
      0  = no significant move (SKIP)
    """
    future_return = df["close"].shift(-forward_candles) / df["close"] - 1
    labels = pd.Series(0, index=df.index)
    labels[future_return >= min_move_pct] = 1
    labels[future_return <= -min_move_pct] = -1
    return labels
