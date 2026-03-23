"""
Volume Profile — VPOC, VAH, VAL calculation.

Volume Profile shows how much volume traded at each price level.
Key levels:
  VPOC (Volume Point of Control) — price with the most volume = strongest magnet
  VAH  (Value Area High)         — top of 70% volume range = resistance in ranges
  VAL  (Value Area Low)          — bottom of 70% volume range = support in ranges

Trading rules:
  Ranging market:  buy near VAL, sell near VAH, VPOC acts as target
  Trending market: breakout above VAH = bullish; below VAL = bearish
  Scalping:        avoid entries at VPOC (congestion), use HVN/LVN for fast moves
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional
from dataclasses import dataclass


@dataclass
class VolumeProfileLevels:
    vpoc: float             # Point of Control (highest volume price)
    vah: float              # Value Area High (top of 70% volume)
    val: float              # Value Area Low (bottom of 70% volume)
    total_volume: float
    price_buckets: pd.Series  # Full histogram for advanced use


def calculate_volume_profile(
    df: pd.DataFrame,
    num_buckets: int = 50,
    value_area_pct: float = 0.70,
) -> VolumeProfileLevels:
    """
    Calculate Volume Profile levels from OHLCV data.

    Args:
        df:              OHLCV DataFrame
        num_buckets:     Number of price levels to group into
        value_area_pct:  Percentage of volume to include in value area (default 70%)
    """
    price_min = df["low"].min()
    price_max = df["high"].max()

    if price_max <= price_min:
        mid = (price_max + price_min) / 2
        return VolumeProfileLevels(vpoc=mid, vah=mid, val=mid,
                                   total_volume=df["volume"].sum(),
                                   price_buckets=pd.Series())

    # Create price buckets
    bucket_size = (price_max - price_min) / num_buckets
    bins = np.linspace(price_min, price_max, num_buckets + 1)

    # Distribute each candle's volume across buckets it spans
    volume_at_price = np.zeros(num_buckets)
    for _, row in df.iterrows():
        candle_low = float(row["low"])
        candle_high = float(row["high"])
        vol = float(row["volume"])

        lo_idx = max(0, int((candle_low - price_min) / bucket_size))
        hi_idx = min(num_buckets - 1, int((candle_high - price_min) / bucket_size))

        span = hi_idx - lo_idx + 1
        if span > 0:
            volume_at_price[lo_idx:hi_idx + 1] += vol / span

    bucket_prices = (bins[:-1] + bins[1:]) / 2  # Mid-price of each bucket
    price_series = pd.Series(volume_at_price, index=bucket_prices)

    total_volume = volume_at_price.sum()
    vpoc_idx = np.argmax(volume_at_price)
    vpoc = bucket_prices[vpoc_idx]

    # Value Area: expand from VPOC until 70% of volume is captured
    vah, val = _calculate_value_area(volume_at_price, bucket_prices, vpoc_idx,
                                     total_volume, value_area_pct)

    return VolumeProfileLevels(
        vpoc=round(vpoc, 6),
        vah=round(vah, 6),
        val=round(val, 6),
        total_volume=total_volume,
        price_buckets=price_series,
    )


def _calculate_value_area(
    volumes: np.ndarray,
    prices: np.ndarray,
    poc_idx: int,
    total_vol: float,
    target_pct: float,
) -> tuple:
    """Expand outward from VPOC until target_pct of total volume is included."""
    target_vol = total_vol * target_pct
    accumulated = volumes[poc_idx]
    hi_idx = poc_idx
    lo_idx = poc_idx

    while accumulated < target_vol:
        can_go_up = hi_idx < len(volumes) - 1
        can_go_down = lo_idx > 0

        if not can_go_up and not can_go_down:
            break

        up_vol = volumes[hi_idx + 1] if can_go_up else -1
        down_vol = volumes[lo_idx - 1] if can_go_down else -1

        if up_vol >= down_vol:
            hi_idx += 1
            accumulated += up_vol
        else:
            lo_idx -= 1
            accumulated += down_vol

    return prices[hi_idx], prices[lo_idx]


class VolumeProfileFilter:
    """
    Entry filter using Volume Profile levels.
    Prevents entries in unfavorable price zones.
    """

    def __init__(self, proximity_pct: float = 0.005):
        self.proximity_pct = proximity_pct  # Within 0.5% of level = "at level"
        self._profile: Optional[VolumeProfileLevels] = None

    def update(self, df: pd.DataFrame):
        """Recalculate profile from recent data (call daily or on 1h candle)."""
        self._profile = calculate_volume_profile(df)

    def allows_long(self, price: float) -> bool:
        """
        Block long entry if price is at or above VAH (overbought in range).
        Best longs are near VAL or VPOC.
        """
        if not self._profile:
            return True
        vah = self._profile.vah
        return price < vah * (1 + self.proximity_pct)

    def allows_short(self, price: float) -> bool:
        """
        Block short entry if price is at or below VAL (oversold in range).
        Best shorts are near VAH or VPOC.
        """
        if not self._profile:
            return True
        val = self._profile.val
        return price > val * (1 - self.proximity_pct)

    def is_at_vpoc(self, price: float) -> bool:
        """Price is at VPOC — expect mean-reversion or congestion."""
        if not self._profile:
            return False
        return abs(price - self._profile.vpoc) / self._profile.vpoc < self.proximity_pct

    def get_nearest_target(self, price: float, side: str) -> Optional[float]:
        """Return nearest Volume Profile level as a take-profit target."""
        if not self._profile:
            return None
        if side == "BUY":
            # Target VPOC if above, then VAH
            if price < self._profile.vpoc:
                return self._profile.vpoc
            return self._profile.vah
        else:
            if price > self._profile.vpoc:
                return self._profile.vpoc
            return self._profile.val

    @property
    def levels(self) -> Optional[VolumeProfileLevels]:
        return self._profile
