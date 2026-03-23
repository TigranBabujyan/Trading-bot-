"""
On-Chain Data Integration — exchange flows, whale activity, open interest.

Data sources (all with free tiers):
  CryptoQuant API — exchange inflows/outflows, funding rates, OI
  Glassnode API   — accumulation trend score, whale activity
  Binance API     — open interest and funding rates (already integrated via exchange.py)

These signals act as MACRO FILTERS in the risk manager:
  Large exchange inflow  → selling pressure imminent → pause new longs
  Whale accumulation     → bullish bias → favor longs
  High OI + positive FR  → crowded longs → short squeeze risk → caution on longs
"""

import time
import logging
import requests
from typing import Optional, Dict
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class OnChainSignal:
    """Consolidated on-chain signals for risk manager consumption."""
    exchange_flow_bias: str = "NEUTRAL"   # "BULLISH", "BEARISH", "NEUTRAL"
    whale_bias: str = "NEUTRAL"           # "ACCUMULATING", "DISTRIBUTING", "NEUTRAL"
    oi_funding_risk: str = "NORMAL"       # "LONG_CROWDED", "SHORT_CROWDED", "NORMAL"
    overall_bias: str = "NEUTRAL"         # "BULLISH", "BEARISH", "NEUTRAL"
    confidence: float = 0.5
    last_updated: float = field(default_factory=time.time)


class OnChainAnalyzer:
    """
    Fetches and aggregates on-chain signals from multiple sources.
    Caches results to avoid excessive API calls.
    """

    CACHE_TTL = 3600  # 1 hour

    def __init__(self, cryptoquant_key: str = "", glassnode_key: str = ""):
        self._cq_key = cryptoquant_key
        self._gn_key = glassnode_key
        self._signal = OnChainSignal()
        self._last_fetch = 0.0

    def get_signal(self, exchange_client=None) -> OnChainSignal:
        """Return cached or fresh on-chain signal."""
        if time.time() - self._last_fetch > self.CACHE_TTL:
            self._refresh(exchange_client)
        return self._signal

    def _refresh(self, exchange_client=None):
        """Refresh all on-chain signals."""
        exchange_flow = self._get_exchange_flow_bias()
        whale = self._get_whale_bias()
        oi_risk = self._get_oi_funding_risk(exchange_client)

        # Combine signals into overall bias
        bullish_count = sum([
            exchange_flow == "BULLISH",
            whale == "ACCUMULATING",
            oi_risk == "NORMAL",
        ])
        bearish_count = sum([
            exchange_flow == "BEARISH",
            whale == "DISTRIBUTING",
            oi_risk in ("LONG_CROWDED", "SHORT_CROWDED"),
        ])

        if bullish_count >= 2:
            overall = "BULLISH"
        elif bearish_count >= 2:
            overall = "BEARISH"
        else:
            overall = "NEUTRAL"

        confidence = max(bullish_count, bearish_count) / 3.0

        self._signal = OnChainSignal(
            exchange_flow_bias=exchange_flow,
            whale_bias=whale,
            oi_funding_risk=oi_risk,
            overall_bias=overall,
            confidence=confidence,
            last_updated=time.time(),
        )
        self._last_fetch = time.time()
        logger.info(
            "On-chain signal refreshed: flow=%s whale=%s oi_risk=%s overall=%s confidence=%.2f",
            exchange_flow, whale, oi_risk, overall, confidence,
        )

    def _get_exchange_flow_bias(self) -> str:
        """
        Determine exchange flow bias.
        Large inflows to exchanges → selling pressure (BEARISH)
        Large outflows → accumulation (BULLISH)
        Uses CryptoQuant if key available, otherwise Binance OI as proxy.
        """
        if not self._cq_key:
            return "NEUTRAL"  # No API key — skip this signal

        try:
            url = "https://api.cryptoquant.com/v1/btc/exchange-flows/netflow"
            headers = {"Authorization": f"Bearer {self._cq_key}"}
            params = {"window": "hour", "limit": 24}
            resp = requests.get(url, headers=headers, params=params, timeout=10)
            if resp.status_code != 200:
                return "NEUTRAL"
            data = resp.json().get("result", {}).get("data", [])
            if not data:
                return "NEUTRAL"

            # Average net flow over last 24 hours
            avg_flow = sum(float(d.get("netflow_total", 0)) for d in data) / len(data)

            if avg_flow > 1000:   # Large inflow (BTC) → bearish
                return "BEARISH"
            elif avg_flow < -1000:  # Large outflow → bullish
                return "BULLISH"
            return "NEUTRAL"

        except Exception as e:
            logger.debug("Exchange flow API error: %s", e)
            return "NEUTRAL"

    def _get_whale_bias(self) -> str:
        """
        Determine whale accumulation/distribution bias.
        Uses Glassnode Accumulation Trend Score if key available.
        Score near 1.0 = aggressive accumulation (BULLISH)
        Score near 0.0 = distribution (BEARISH)
        """
        if not self._gn_key:
            return "NEUTRAL"

        try:
            url = "https://api.glassnode.com/v1/metrics/supply/accumulation_trend_score"
            params = {
                "a": "BTC",
                "api_key": self._gn_key,
                "i": "24h",
                "limit": 1,
            }
            resp = requests.get(url, params=params, timeout=10)
            if resp.status_code != 200:
                return "NEUTRAL"
            data = resp.json()
            if not data:
                return "NEUTRAL"

            score = float(data[-1].get("v", 0.5))

            if score >= 0.8:
                return "ACCUMULATING"
            elif score <= 0.2:
                return "DISTRIBUTING"
            return "NEUTRAL"

        except Exception as e:
            logger.debug("Glassnode API error: %s", e)
            return "NEUTRAL"

    def _get_oi_funding_risk(self, exchange_client=None) -> str:
        """
        Detect crowded positioning via Binance Open Interest + Funding Rate.
        High OI + positive funding = longs crowded = short squeeze risk.
        High OI + negative funding = shorts crowded = long squeeze risk.
        """
        if not exchange_client:
            return "NORMAL"

        try:
            # Get funding rates for major pairs
            rates = exchange_client.get_all_funding_rates()
            btc_rate = rates.get("BTCUSDT", 0)
            eth_rate = rates.get("ETHUSDT", 0)
            avg_rate = (btc_rate + eth_rate) / 2

            if avg_rate > 0.001:    # >0.1% funding rate = longs crowded
                return "LONG_CROWDED"
            elif avg_rate < -0.001:  # Negative funding = shorts crowded
                return "SHORT_CROWDED"
            return "NORMAL"

        except Exception as e:
            logger.debug("OI/funding risk check failed: %s", e)
            return "NORMAL"
