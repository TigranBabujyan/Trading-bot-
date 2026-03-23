"""
Liquidity Sweep Detector — identifies stop-hunt patterns and liquidity pools.

Smart money routinely sweeps liquidity (triggering retail stop-losses) before
reversing. Detecting these patterns lets the bot:
  1. Avoid entering at obvious stop-loss zones
  2. Enter AFTER a sweep completes (high-probability reversals)

Key concepts:
  Liquidity Pool   — cluster of stops resting at equal highs/lows
  Sweep            — wick pierces the pool AND closes back inside range
  Safe Stop Offset — place stops 0.5% beyond the swept level (not at it)
"""

import pandas as pd
import numpy as np
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class LiquidityLevel:
    price: float
    level_type: str   # "HIGH" or "LOW"
    candle_idx: int
    strength: int     # How many times price touched this level (higher = more stops)


@dataclass
class SweepSignal:
    direction: str    # "BULLISH" (swept lows → expect bounce up) or "BEARISH" (swept highs → expect drop)
    swept_price: float
    current_price: float
    confidence: float  # 0.0–1.0


def find_equal_levels(df: pd.DataFrame, lookback: int = 20, tolerance_pct: float = 0.003) -> List[LiquidityLevel]:
    """
    Find price levels where highs or lows cluster (equal highs / equal lows).
    These are liquidity pools where stop-losses accumulate.

    tolerance_pct: two prices are "equal" if within 0.3% of each other
    """
    levels: List[LiquidityLevel] = []
    n = len(df)
    window = min(lookback, n)

    recent = df.iloc[-window:]

    # Find equal highs
    highs = recent["high"].values
    for i in range(len(highs)):
        cluster = [j for j in range(len(highs)) if abs(highs[j] - highs[i]) / highs[i] < tolerance_pct]
        if len(cluster) >= 2:  # At least 2 touches = liquidity pool
            avg_price = np.mean(highs[cluster])
            levels.append(LiquidityLevel(
                price=avg_price,
                level_type="HIGH",
                candle_idx=n - window + i,
                strength=len(cluster),
            ))

    # Find equal lows
    lows = recent["low"].values
    for i in range(len(lows)):
        cluster = [j for j in range(len(lows)) if abs(lows[j] - lows[i]) / lows[i] < tolerance_pct]
        if len(cluster) >= 2:
            avg_price = np.mean(lows[cluster])
            levels.append(LiquidityLevel(
                price=avg_price,
                level_type="LOW",
                candle_idx=n - window + i,
                strength=len(cluster),
            ))

    # Deduplicate levels that are too close to each other
    unique_levels = []
    for level in levels:
        if not any(abs(l.price - level.price) / level.price < tolerance_pct * 2 for l in unique_levels):
            unique_levels.append(level)

    return unique_levels


def detect_sweep(df: pd.DataFrame, lookback: int = 20, min_wick_pct: float = 0.002) -> Optional[SweepSignal]:
    """
    Detect if the most recent candle swept a liquidity level.

    A sweep is confirmed when:
      - Wick pierces a known liquidity level
      - Candle body closes BACK INSIDE the previous range
      - Wick is at least min_wick_pct % of price

    Returns SweepSignal if a sweep is detected, None otherwise.
    """
    if len(df) < 5:
        return None

    last = df.iloc[-1]
    prev = df.iloc[-2]
    current_close = float(last["close"])
    current_open = float(last["open"])
    current_high = float(last["high"])
    current_low = float(last["low"])
    prev_high = float(prev["high"])
    prev_low = float(prev["low"])

    body_high = max(current_open, current_close)
    body_low = min(current_open, current_close)
    upper_wick = current_high - body_high
    lower_wick = body_low - current_low

    # Bullish sweep: wick went below previous low, but closed back above it
    if (current_low < prev_low and
            current_close > prev_low and
            lower_wick / current_low > min_wick_pct):

        levels = find_equal_levels(df.iloc[:-1], lookback)
        nearby_lows = [l for l in levels if l.level_type == "LOW" and
                       abs(l.price - current_low) / current_low < 0.005]

        confidence = 0.6
        if nearby_lows:
            confidence = min(0.95, 0.6 + max(l.strength for l in nearby_lows) * 0.1)

        return SweepSignal(
            direction="BULLISH",
            swept_price=current_low,
            current_price=current_close,
            confidence=confidence,
        )

    # Bearish sweep: wick went above previous high, but closed back below it
    if (current_high > prev_high and
            current_close < prev_high and
            upper_wick / current_high > min_wick_pct):

        levels = find_equal_levels(df.iloc[:-1], lookback)
        nearby_highs = [l for l in levels if l.level_type == "HIGH" and
                        abs(l.price - current_high) / current_high < 0.005]

        confidence = 0.6
        if nearby_highs:
            confidence = min(0.95, 0.6 + max(l.strength for l in nearby_highs) * 0.1)

        return SweepSignal(
            direction="BEARISH",
            swept_price=current_high,
            current_price=current_close,
            confidence=confidence,
        )

    return None


def is_near_liquidity_zone(
    price: float,
    df: pd.DataFrame,
    lookback: int = 20,
    proximity_pct: float = 0.003,
) -> bool:
    """
    Check if a price is dangerously close to a liquidity zone (stop-hunt risk).
    Use to avoid placing entries or stops at these obvious levels.
    """
    levels = find_equal_levels(df, lookback)
    for level in levels:
        if abs(level.price - price) / price < proximity_pct:
            return True
    return False


def safe_stop_price(entry_price: float, side: str, df: pd.DataFrame, base_pct: float = 0.004) -> float:
    """
    Calculate a stop-loss price that is NOT at an obvious liquidity zone.
    Moves stop 0.5% beyond the nearest swept level to avoid being hunted.
    """
    levels = find_equal_levels(df)
    relevant = [l for l in levels if l.level_type == ("LOW" if side == "BUY" else "HIGH")]

    if side == "BUY":
        # Stop below entry — find nearest low level below entry
        below = [l for l in relevant if l.price < entry_price]
        if below:
            nearest = max(below, key=lambda l: l.price)
            return nearest.price * (1 - base_pct)  # 0.4% below liquidity level
        return entry_price * (1 - base_pct)
    else:
        # Stop above entry — find nearest high level above entry
        above = [l for l in relevant if l.price > entry_price]
        if above:
            nearest = min(above, key=lambda l: l.price)
            return nearest.price * (1 + base_pct)
        return entry_price * (1 + base_pct)
