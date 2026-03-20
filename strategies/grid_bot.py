"""
Grid Trading Bot — places buy/sell orders at fixed price intervals.

Logic:
- Divide price range into N grid levels
- Place buy orders below current price, sell orders above
- When a buy is filled, immediately place a sell one level up
- When a sell is filled, immediately place a buy one level down
- Grid range auto-adjusted using ATR

Best in: ranging/sideways markets
"""

import logging
import math
from typing import Dict, List, Optional
from core.exchange import ExchangeClient
from core.portfolio import Portfolio
from risk.risk_manager import RiskManager
from indicators.technical import atr
import config

logger = logging.getLogger(__name__)


class GridLevel:
    def __init__(self, price: float, order_id: Optional[int] = None, filled: bool = False):
        self.price = price
        self.order_id = order_id
        self.filled = filled
        self.side = None  # BUY or SELL


class GridBot:
    """
    Spot/Futures grid trading bot for a single symbol.
    Each symbol gets its own GridBot instance.
    """

    name = "grid_bot"

    def __init__(
        self,
        symbol: str,
        exchange: ExchangeClient,
        portfolio: Portfolio,
        risk_manager: RiskManager,
    ):
        self.symbol = symbol
        self.exchange = exchange
        self.portfolio = portfolio
        self.risk_manager = risk_manager
        self._cfg = config.GRID_BOT_CONFIG
        self._grid_levels: List[GridLevel] = []
        self._active = False
        self._invested_usdt = 0.0

    def setup_grid(self, df) -> bool:
        """
        Initialize grid around current price using ATR for range.
        Returns True if grid was set up successfully.
        """
        try:
            current_price = float(df["close"].iloc[-1])
            atr_val = atr(df, self._cfg["atr_period"]).iloc[-1]
            if math.isnan(atr_val):
                atr_val = current_price * 0.02  # Fallback: 2%

            grid_range = atr_val * self._cfg["atr_multiplier"]
            low_price = current_price - grid_range
            high_price = current_price + grid_range

            levels = self._cfg["grid_levels"]
            step = (high_price - low_price) / levels

            self._grid_levels = []
            for i in range(levels + 1):
                price = low_price + i * step
                level = GridLevel(price=round(price, 6))
                if price < current_price:
                    level.side = "BUY"
                elif price > current_price:
                    level.side = "SELL"
                self._grid_levels.append(level)

            logger.info(
                "[grid_bot] Grid set up for %s: %d levels, range %.4f – %.4f (step %.4f)",
                self.symbol, levels, low_price, high_price, step,
            )
            self._place_initial_orders()
            self._active = True
            return True
        except Exception as e:
            logger.error("[grid_bot] Failed to set up grid for %s: %s", self.symbol, e)
            return False

    def _place_initial_orders(self):
        """Place all initial buy and sell limit orders."""
        usdt_per_level = self.risk_manager.calculate_grid_allocation(
            self.symbol, self._cfg["grid_levels"]
        )
        for level in self._grid_levels:
            if level.side is None:
                continue
            quantity = round(usdt_per_level / level.price, 6)
            try:
                result = self.exchange.place_spot_order(
                    symbol=self.symbol,
                    side=level.side,
                    order_type="LIMIT",
                    quantity=quantity,
                    price=level.price,
                )
                level.order_id = result["orderId"]
                self._invested_usdt += usdt_per_level
                logger.debug("[grid_bot] Placed %s limit @ %.6f for %s",
                           level.side, level.price, self.symbol)
            except Exception as e:
                logger.error("[grid_bot] Failed to place grid order for %s @ %.6f: %s",
                           self.symbol, level.price, e)

    def on_order_filled(self, filled_price: float, filled_side: str):
        """
        Called when a grid order is filled.
        Immediately places counter-order one level in the opposite direction.
        """
        for i, level in enumerate(self._grid_levels):
            if abs(level.price - filled_price) < 0.001 * filled_price and level.side == filled_side:
                level.filled = True
                logger.info("[grid_bot] %s order filled at %.6f for %s",
                           filled_side, filled_price, self.symbol)

                # Place counter order
                if filled_side == "BUY" and i + 1 < len(self._grid_levels):
                    sell_level = self._grid_levels[i + 1]
                    self._place_counter_order(sell_level, "SELL")
                elif filled_side == "SELL" and i - 1 >= 0:
                    buy_level = self._grid_levels[i - 1]
                    self._place_counter_order(buy_level, "BUY")
                break

    def _place_counter_order(self, level: GridLevel, side: str):
        usdt_per_level = self.risk_manager.calculate_grid_allocation(
            self.symbol, self._cfg["grid_levels"]
        )
        quantity = round(usdt_per_level / level.price, 6)
        try:
            result = self.exchange.place_spot_order(
                symbol=self.symbol,
                side=side,
                order_type="LIMIT",
                quantity=quantity,
                price=level.price,
            )
            level.order_id = result["orderId"]
            level.side = side
            level.filled = False
            logger.info("[grid_bot] Counter %s order placed @ %.6f for %s",
                       side, level.price, self.symbol)
        except Exception as e:
            logger.error("[grid_bot] Counter order failed for %s: %s", self.symbol, e)

    def cancel_all(self):
        """Cancel all open grid orders."""
        try:
            self.exchange.cancel_all_futures_orders(self.symbol)
            self._active = False
            logger.info("[grid_bot] All grid orders cancelled for %s", self.symbol)
        except Exception as e:
            logger.error("[grid_bot] Failed to cancel grid orders: %s", e)

    @property
    def is_active(self) -> bool:
        return self._active
