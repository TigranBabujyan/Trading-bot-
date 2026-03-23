"""
Fear & Greed Index sentiment integration.

Source: Alternative.me API (free, no API key required)
Updates every hour and caches the result.

Sentiment zones:
  0–24   Extreme Fear  → contrarian LONG bias, avoid new shorts
  25–49  Fear          → slight LONG bias
  50–74  Greed         → slight SHORT bias / neutral
  75–100 Extreme Greed → contrarian SHORT bias, avoid new longs
"""

import time
import logging
import requests
from typing import Optional

logger = logging.getLogger(__name__)

FEAR_GREED_API = "https://api.alternative.me/fng/?limit=1"
CACHE_TTL_SECONDS = 3600  # Refresh every 1 hour


class SentimentZone:
    EXTREME_FEAR = "EXTREME_FEAR"
    FEAR = "FEAR"
    NEUTRAL = "NEUTRAL"
    GREED = "GREED"
    EXTREME_GREED = "EXTREME_GREED"


class FearGreedSentiment:
    """Fetches and caches the Crypto Fear & Greed Index."""

    def __init__(self):
        self._score: Optional[int] = None
        self._last_fetch: float = 0.0
        self._zone: str = SentimentZone.NEUTRAL

    def get_score(self) -> int:
        """Return current Fear & Greed score (0–100). Cached for 1 hour."""
        if time.time() - self._last_fetch > CACHE_TTL_SECONDS:
            self._fetch()
        return self._score if self._score is not None else 50

    def get_zone(self) -> str:
        """Return the current sentiment zone."""
        self.get_score()  # Ensure cache is fresh
        return self._zone

    def allows_long(self) -> bool:
        """
        True if sentiment allows new LONG entries.
        Block longs only in Extreme Greed (market overheated).
        """
        zone = self.get_zone()
        return zone != SentimentZone.EXTREME_GREED

    def allows_short(self) -> bool:
        """
        True if sentiment allows new SHORT entries.
        Block shorts only in Extreme Fear (market oversold).
        """
        zone = self.get_zone()
        return zone != SentimentZone.EXTREME_FEAR

    def get_stop_multiplier(self) -> float:
        """
        Returns stop-loss width multiplier based on sentiment.
        Extreme zones = wider stops (higher volatility expected).
        """
        zone = self.get_zone()
        if zone in (SentimentZone.EXTREME_FEAR, SentimentZone.EXTREME_GREED):
            return 1.5  # 50% wider stops in extreme zones
        return 1.0

    def _fetch(self):
        """Fetch from Alternative.me API with retry."""
        try:
            resp = requests.get(FEAR_GREED_API, timeout=8)
            resp.raise_for_status()
            data = resp.json()
            score = int(data["data"][0]["value"])
            self._score = score
            self._zone = self._classify(score)
            self._last_fetch = time.time()
            logger.info("Fear & Greed Index: %d (%s)", score, self._zone)
        except Exception as e:
            logger.warning("Failed to fetch Fear & Greed Index: %s — using cached value", e)

    @staticmethod
    def _classify(score: int) -> str:
        if score <= 24:
            return SentimentZone.EXTREME_FEAR
        elif score <= 49:
            return SentimentZone.FEAR
        elif score <= 74:
            return SentimentZone.GREED
        else:
            return SentimentZone.EXTREME_GREED
