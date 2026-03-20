"""
Funding Rate Arbitrage Strategy.

Logic:
- Monitor funding rates on Binance perpetual futures
- When funding rate > threshold (0.1%):
    - If rate is positive (longs pay shorts): SHORT the perp, BUY spot (delta-neutral)
    - If rate is negative (shorts pay longs): LONG the perp, SELL spot
- Collect funding payment every 8 hours
- Exit when funding rate normalizes (< 0.03%)

Risk: Low directional risk (delta-neutral), but execution risk and liquidation risk on futures side.
"""

import asyncio
import logging
from typing import Dict
from core.exchange import ExchangeClient
from core.order_manager import OrderManager
from core.portfolio import Portfolio
from risk.risk_manager import RiskManager
import config

logger = logging.getLogger(__name__)


class FundingRateArb:
    name = "funding_rate_arb"

    def __init__(
        self,
        exchange: ExchangeClient,
        order_manager: OrderManager,
        portfolio: Portfolio,
        risk_manager: RiskManager,
    ):
        self.exchange = exchange
        self.order_manager = order_manager
        self.portfolio = portfolio
        self.risk_manager = risk_manager
        self._cfg = config.FUNDING_RATE_ARB_CONFIG
        self._active_arbs: Dict[str, dict] = {}  # symbol -> arb info

    async def run(self):
        """Main loop: check funding rates and manage arb positions."""
        logger.info("[funding_rate_arb] Started. Checking every %ds",
                   self._cfg["check_interval_seconds"])
        while True:
            try:
                await self._check_opportunities()
                await self._manage_existing_arbs()
            except Exception as e:
                logger.error("[funding_rate_arb] Error: %s", e)
            await asyncio.sleep(self._cfg["check_interval_seconds"])

    async def _check_opportunities(self):
        """Scan all configured pairs for high funding rate opportunities."""
        try:
            rates = self.exchange.get_all_funding_rates()
        except Exception as e:
            logger.error("[funding_rate_arb] Failed to get funding rates: %s", e)
            return

        for symbol in self._cfg["pairs"]:
            if symbol in self._active_arbs:
                continue  # Already in this arb

            rate = rates.get(symbol, 0.0)
            abs_rate = abs(rate)

            if abs_rate < self._cfg["min_funding_rate"]:
                continue

            try:
                if not self.risk_manager.check_can_trade():
                    break
            except Exception as e:
                logger.warning("[funding_rate_arb] Cannot trade: %s", e)
                break

            logger.info(
                "[funding_rate_arb] Opportunity found: %s funding=%.4f%%",
                symbol, rate * 100,
            )

            # Determine position direction
            if rate > 0:
                # Longs pay shorts → short futures, buy spot
                futures_side = "SELL"
                spot_side = "BUY"
            else:
                # Shorts pay longs → long futures, sell spot
                futures_side = "BUY"
                spot_side = "SELL"

            await self._enter_arb(symbol, futures_side, spot_side, rate)

    async def _enter_arb(self, symbol: str, futures_side: str, spot_side: str, funding_rate: float):
        """Enter a delta-neutral arb position."""
        try:
            ticker = self.exchange.get_ticker(symbol)
            price = float(ticker["price"])
            equity = self.portfolio.get_total_equity()
            allocation = equity * 0.05  # Use 5% of equity per arb
            quantity = round(allocation / price, 4)

            if quantity <= 0:
                return

            # Open futures position (no leverage for arb — delta neutral)
            futures_order = self.order_manager.order_manager if hasattr(self.order_manager, 'order_manager') else None
            futures_result = self.exchange.place_futures_order(
                symbol=symbol,
                side=futures_side,
                order_type="MARKET",
                quantity=quantity,
            )

            # Open spot position
            spot_result = self.exchange.place_spot_order(
                symbol=symbol,
                side=spot_side,
                order_type="MARKET",
                quantity=quantity,
            )

            self._active_arbs[symbol] = {
                "futures_side": futures_side,
                "spot_side": spot_side,
                "entry_price": price,
                "quantity": quantity,
                "entry_funding_rate": funding_rate,
            }
            self.risk_manager.on_position_opened()
            logger.info(
                "[funding_rate_arb] Entered arb %s | futures=%s spot=%s @ %.4f qty=%.4f | rate=%.4f%%",
                symbol, futures_side, spot_side, price, quantity, funding_rate * 100,
            )

        except Exception as e:
            logger.error("[funding_rate_arb] Failed to enter arb %s: %s", symbol, e)

    async def _manage_existing_arbs(self):
        """Check if any active arbs should be exited (funding rate normalized)."""
        if not self._active_arbs:
            return

        try:
            rates = self.exchange.get_all_funding_rates()
        except Exception as e:
            logger.error("[funding_rate_arb] Failed to get rates for management: %s", e)
            return

        exit_threshold = self._cfg["min_funding_rate"] * 0.3  # Exit at 30% of entry threshold

        for symbol, arb in list(self._active_arbs.items()):
            current_rate = rates.get(symbol, 0.0)
            if abs(current_rate) < exit_threshold:
                logger.info("[funding_rate_arb] Exiting arb %s — rate normalized to %.4f%%",
                           symbol, current_rate * 100)
                await self._exit_arb(symbol, arb)

    async def _exit_arb(self, symbol: str, arb: dict):
        """Close both futures and spot legs of the arb."""
        try:
            close_futures_side = "BUY" if arb["futures_side"] == "SELL" else "SELL"
            close_spot_side = "SELL" if arb["spot_side"] == "BUY" else "BUY"

            self.exchange.place_futures_order(
                symbol=symbol, side=close_futures_side, order_type="MARKET",
                quantity=arb["quantity"], reduce_only=True,
            )
            self.exchange.place_spot_order(
                symbol=symbol, side=close_spot_side, order_type="MARKET",
                quantity=arb["quantity"],
            )

            del self._active_arbs[symbol]
            self.risk_manager.on_position_closed()
            logger.info("[funding_rate_arb] Exited arb %s", symbol)

        except Exception as e:
            logger.error("[funding_rate_arb] Failed to exit arb %s: %s", symbol, e)
