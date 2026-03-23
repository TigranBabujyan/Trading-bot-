"""
Smart Money Concepts (SMC) — Order Blocks, Break of Structure, Change of Character.

Institutional algorithms leave footprints in price action. SMC identifies:

  Order Block (OB):
    Bullish OB — last bearish candle before a strong up-move (institutions bought here)
    Bearish OB — last bullish candle before a strong down-move (institutions sold here)
    Price returning to OB = high-probability trade zone (65–75% bounce rate)

  Break of Structure (BOS):
    Price closes beyond a previous swing high (bullish BOS) or low (bearish BOS)
    Confirms trend continuation

  Change of Character (ChoCH):
    First BOS against the prevailing trend = potential reversal warning
"""

import pandas as pd
import numpy as np
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class OrderBlock:
    ob_type: str       # "BULLISH" or "BEARISH"
    high: float
    low: float
    mid: float
    candle_idx: int    # Index in original DataFrame
    strength: float    # Size of the impulse move that followed (larger = stronger OB)
    tested: bool = False  # True if price has already returned to this OB


@dataclass
class StructureEvent:
    event_type: str    # "BOS_BULLISH", "BOS_BEARISH", "CHOCH_BULLISH", "CHOCH_BEARISH"
    price: float
    candle_idx: int


def find_swing_highs(df: pd.DataFrame, lookback: int = 5) -> List[int]:
    """Return indices of swing high candles (local maxima)."""
    highs = df["high"].values
    swings = []
    for i in range(lookback, len(highs) - lookback):
        if highs[i] == max(highs[i - lookback:i + lookback + 1]):
            swings.append(i)
    return swings


def find_swing_lows(df: pd.DataFrame, lookback: int = 5) -> List[int]:
    """Return indices of swing low candles (local minima)."""
    lows = df["low"].values
    swings = []
    for i in range(lookback, len(lows) - lookback):
        if lows[i] == min(lows[i - lookback:i + lookback + 1]):
            swings.append(i)
    return swings


def detect_order_blocks(
    df: pd.DataFrame,
    swing_lookback: int = 5,
    impulse_threshold_pct: float = 0.01,
    max_blocks: int = 5,
) -> List[OrderBlock]:
    """
    Detect institutional order blocks.

    Bullish OB: The last bearish (red) candle before a bullish impulse move
    Bearish OB: The last bullish (green) candle before a bearish impulse move

    impulse_threshold_pct: Min move required after OB to qualify as impulse
    """
    blocks: List[OrderBlock] = []
    closes = df["close"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    n = len(df)

    for i in range(1, n - 3):
        # Bullish OB: bearish candle at i, followed by strong up-move
        if closes[i] < opens[i]:  # Bearish candle
            # Check if a significant up-move follows in next 3 candles
            future_high = max(highs[i + 1:min(i + 4, n)])
            impulse = (future_high - highs[i]) / highs[i]
            if impulse >= impulse_threshold_pct:
                blocks.append(OrderBlock(
                    ob_type="BULLISH",
                    high=highs[i],
                    low=lows[i],
                    mid=(highs[i] + lows[i]) / 2,
                    candle_idx=i,
                    strength=impulse,
                ))

        # Bearish OB: bullish candle at i, followed by strong down-move
        if closes[i] > opens[i]:  # Bullish candle
            future_low = min(lows[i + 1:min(i + 4, n)])
            impulse = (lows[i] - future_low) / lows[i]
            if impulse >= impulse_threshold_pct:
                blocks.append(OrderBlock(
                    ob_type="BEARISH",
                    high=highs[i],
                    low=lows[i],
                    mid=(highs[i] + lows[i]) / 2,
                    candle_idx=i,
                    strength=impulse,
                ))

    # Return most recent and strongest blocks
    blocks.sort(key=lambda b: (b.candle_idx, b.strength), reverse=True)
    return blocks[:max_blocks]


def detect_structure_events(df: pd.DataFrame, swing_lookback: int = 5) -> List[StructureEvent]:
    """
    Detect Break of Structure (BOS) and Change of Character (ChoCH).

    BOS: price closes beyond a previous swing high/low, confirming trend
    ChoCH: first BOS against prevailing trend = potential reversal
    """
    events: List[StructureEvent] = []
    swing_highs = find_swing_highs(df, swing_lookback)
    swing_lows = find_swing_lows(df, swing_lookback)
    closes = df["close"].values
    n = len(df)

    last_trend = None  # "UP" or "DOWN"

    for i in range(swing_lookback * 2, n):
        # Check for bullish BOS (close above previous swing high)
        prev_highs_before_i = [h for h in swing_highs if h < i - swing_lookback]
        if prev_highs_before_i:
            last_swing_high = df["high"].iloc[prev_highs_before_i[-1]]
            if closes[i] > last_swing_high:
                if last_trend == "DOWN":
                    events.append(StructureEvent("CHOCH_BULLISH", closes[i], i))
                else:
                    events.append(StructureEvent("BOS_BULLISH", closes[i], i))
                last_trend = "UP"

        # Check for bearish BOS (close below previous swing low)
        prev_lows_before_i = [l for l in swing_lows if l < i - swing_lookback]
        if prev_lows_before_i:
            last_swing_low = df["low"].iloc[prev_lows_before_i[-1]]
            if closes[i] < last_swing_low:
                if last_trend == "UP":
                    events.append(StructureEvent("CHOCH_BEARISH", closes[i], i))
                else:
                    events.append(StructureEvent("BOS_BEARISH", closes[i], i))
                last_trend = "DOWN"

    return events


def is_price_in_order_block(price: float, blocks: List[OrderBlock], ob_type: str) -> Optional[OrderBlock]:
    """
    Check if current price is inside an order block of the given type.
    Returns the OrderBlock if found, None otherwise.
    """
    for block in blocks:
        if block.ob_type == ob_type and block.low <= price <= block.high:
            return block
    return None


class SMCAnalyzer:
    """
    Unified SMC analysis interface for use in strategies.

    Usage:
        smc = SMCAnalyzer()
        smc.update(df)
        if smc.bullish_ob_nearby(current_price):
            # High-probability long entry
    """

    def __init__(self, swing_lookback: int = 5, proximity_pct: float = 0.005):
        self.swing_lookback = swing_lookback
        self.proximity_pct = proximity_pct
        self._blocks: List[OrderBlock] = []
        self._structure: List[StructureEvent] = []

    def update(self, df: pd.DataFrame):
        self._blocks = detect_order_blocks(df, self.swing_lookback)
        self._structure = detect_structure_events(df, self.swing_lookback)

    def bullish_ob_nearby(self, price: float) -> bool:
        """Price is at or near a bullish order block — potential long entry."""
        for block in self._blocks:
            if block.ob_type != "BULLISH":
                continue
            # Price within 0.5% below the OB high
            if block.low * (1 - self.proximity_pct) <= price <= block.high * (1 + self.proximity_pct):
                return True
        return False

    def bearish_ob_nearby(self, price: float) -> bool:
        """Price is at or near a bearish order block — potential short entry."""
        for block in self._blocks:
            if block.ob_type != "BEARISH":
                continue
            if block.low * (1 - self.proximity_pct) <= price <= block.high * (1 + self.proximity_pct):
                return True
        return False

    def latest_structure(self) -> Optional[StructureEvent]:
        """Return the most recent structure event."""
        return self._structure[-1] if self._structure else None

    def is_bullish_trend(self) -> bool:
        """True if most recent structure event is bullish BOS or ChoCH."""
        event = self.latest_structure()
        return event is not None and "BULLISH" in event.event_type

    def is_bearish_trend(self) -> bool:
        event = self.latest_structure()
        return event is not None and "BEARISH" in event.event_type
