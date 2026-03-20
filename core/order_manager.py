"""
Order placement, cancellation, and tracking for Spot and Futures.
All orders are routed through the risk manager before execution.
"""

import logging
from typing import Dict, Optional, List
from dataclasses import dataclass, field
from datetime import datetime
from core.exchange import ExchangeClient

logger = logging.getLogger(__name__)


@dataclass
class Order:
    order_id: int
    symbol: str
    side: str          # BUY or SELL
    order_type: str    # MARKET, LIMIT, STOP_MARKET, TAKE_PROFIT_MARKET
    quantity: float
    price: Optional[float]
    stop_price: Optional[float]
    status: str        # NEW, FILLED, CANCELED, PARTIALLY_FILLED
    is_futures: bool
    strategy: str
    created_at: datetime = field(default_factory=datetime.utcnow)
    filled_qty: float = 0.0
    avg_fill_price: float = 0.0
    sl_order_id: Optional[int] = None
    tp_order_id: Optional[int] = None


class OrderManager:
    """Tracks all open and historical orders, delegates execution to ExchangeClient."""

    def __init__(self, exchange: ExchangeClient):
        self.exchange = exchange
        self._open_orders: Dict[int, Order] = {}
        self._order_history: List[Order] = []

    # ─── Futures Orders ────────────────────────────────────────────────────────

    def open_futures_long(
        self,
        symbol: str,
        quantity: float,
        strategy: str,
        leverage: int = 10,
        take_profit_pct: Optional[float] = None,
        stop_loss_pct: Optional[float] = None,
    ) -> Optional[Order]:
        """Open a leveraged long position with optional TP/SL."""
        return self._open_futures_position(
            symbol, "BUY", quantity, strategy, leverage, take_profit_pct, stop_loss_pct
        )

    def open_futures_short(
        self,
        symbol: str,
        quantity: float,
        strategy: str,
        leverage: int = 10,
        take_profit_pct: Optional[float] = None,
        stop_loss_pct: Optional[float] = None,
    ) -> Optional[Order]:
        """Open a leveraged short position with optional TP/SL."""
        return self._open_futures_position(
            symbol, "SELL", quantity, strategy, leverage, take_profit_pct, stop_loss_pct
        )

    def _open_futures_position(
        self,
        symbol: str,
        side: str,
        quantity: float,
        strategy: str,
        leverage: int,
        take_profit_pct: Optional[float],
        stop_loss_pct: Optional[float],
    ) -> Optional[Order]:
        try:
            # Set leverage and margin type
            self.exchange.set_leverage(symbol, leverage)
            self.exchange.set_margin_type(symbol, "ISOLATED")

            # Market entry order
            result = self.exchange.place_futures_order(
                symbol=symbol,
                side=side,
                order_type="MARKET",
                quantity=quantity,
            )
            order = self._build_order(result, strategy, is_futures=True)
            self._open_orders[order.order_id] = order
            logger.info("Opened futures %s %s qty=%.4f leverage=%dx [%s]",
                       side, symbol, quantity, leverage, strategy)

            # Place TP and SL orders
            entry_price = order.avg_fill_price or float(
                self.exchange.get_ticker(symbol)["price"]
            )
            if stop_loss_pct and entry_price > 0:
                order.sl_order_id = self._place_futures_sl(
                    symbol, side, quantity, entry_price, stop_loss_pct
                )
            if take_profit_pct and entry_price > 0:
                order.tp_order_id = self._place_futures_tp(
                    symbol, side, quantity, entry_price, take_profit_pct
                )

            return order

        except Exception as e:
            logger.error("Failed to open futures %s %s: %s", side, symbol, e)
            return None

    def _place_futures_sl(
        self, symbol: str, entry_side: str, quantity: float, entry_price: float, sl_pct: float
    ) -> Optional[int]:
        """Place a stop-loss order. Opposite side of entry."""
        close_side = "SELL" if entry_side == "BUY" else "BUY"
        if entry_side == "BUY":
            stop_price = round(entry_price * (1 - sl_pct / 100), 6)
        else:
            stop_price = round(entry_price * (1 + sl_pct / 100), 6)
        try:
            result = self.exchange.place_futures_order(
                symbol=symbol,
                side=close_side,
                order_type="STOP_MARKET",
                quantity=quantity,
                stop_price=stop_price,
                reduce_only=True,
            )
            logger.info("SL placed at %.6f for %s", stop_price, symbol)
            return result["orderId"]
        except Exception as e:
            logger.error("Failed to place SL for %s: %s", symbol, e)
            return None

    def _place_futures_tp(
        self, symbol: str, entry_side: str, quantity: float, entry_price: float, tp_pct: float
    ) -> Optional[int]:
        """Place a take-profit order."""
        close_side = "SELL" if entry_side == "BUY" else "BUY"
        if entry_side == "BUY":
            stop_price = round(entry_price * (1 + tp_pct / 100), 6)
        else:
            stop_price = round(entry_price * (1 - tp_pct / 100), 6)
        try:
            result = self.exchange.place_futures_order(
                symbol=symbol,
                side=close_side,
                order_type="TAKE_PROFIT_MARKET",
                quantity=quantity,
                stop_price=stop_price,
                reduce_only=True,
            )
            logger.info("TP placed at %.6f for %s", stop_price, symbol)
            return result["orderId"]
        except Exception as e:
            logger.error("Failed to place TP for %s: %s", symbol, e)
            return None

    def close_futures_position(self, symbol: str, strategy: str) -> bool:
        """Market close all open futures positions for a symbol."""
        try:
            position = self.exchange.get_futures_position(symbol)
            if not position:
                return True
            qty = abs(float(position["positionAmt"]))
            side = "SELL" if float(position["positionAmt"]) > 0 else "BUY"
            self.exchange.cancel_all_futures_orders(symbol)
            self.exchange.place_futures_order(
                symbol=symbol, side=side, order_type="MARKET",
                quantity=qty, reduce_only=True
            )
            logger.info("Closed futures position for %s [%s]", symbol, strategy)
            return True
        except Exception as e:
            logger.error("Failed to close futures position %s: %s", symbol, e)
            return False

    def close_all_positions(self):
        """Emergency kill-switch: close all open futures positions."""
        logger.warning("EMERGENCY: Closing all futures positions!")
        positions = self.exchange.get_all_futures_positions()
        for pos in positions:
            self.close_futures_position(pos["symbol"], "kill_switch")

    # ─── Spot Orders ───────────────────────────────────────────────────────────

    def place_spot_buy(self, symbol: str, quantity: float, strategy: str) -> Optional[Order]:
        try:
            result = self.exchange.place_spot_order(
                symbol=symbol, side="BUY", order_type="MARKET", quantity=quantity
            )
            order = self._build_order(result, strategy, is_futures=False)
            self._open_orders[order.order_id] = order
            logger.info("Spot BUY %s qty=%.4f [%s]", symbol, quantity, strategy)
            return order
        except Exception as e:
            logger.error("Spot buy failed %s: %s", symbol, e)
            return None

    def place_spot_sell(self, symbol: str, quantity: float, strategy: str) -> Optional[Order]:
        try:
            result = self.exchange.place_spot_order(
                symbol=symbol, side="SELL", order_type="MARKET", quantity=quantity
            )
            order = self._build_order(result, strategy, is_futures=False)
            self._open_orders[order.order_id] = order
            logger.info("Spot SELL %s qty=%.4f [%s]", symbol, quantity, strategy)
            return order
        except Exception as e:
            logger.error("Spot sell failed %s: %s", symbol, e)
            return None

    # ─── Helpers ───────────────────────────────────────────────────────────────

    def _build_order(self, result: dict, strategy: str, is_futures: bool) -> Order:
        fills = result.get("fills", [])
        avg_price = 0.0
        if fills:
            total_qty = sum(float(f["qty"]) for f in fills)
            avg_price = sum(float(f["price"]) * float(f["qty"]) for f in fills) / total_qty if total_qty else 0.0
        return Order(
            order_id=result["orderId"],
            symbol=result["symbol"],
            side=result["side"],
            order_type=result["type"],
            quantity=float(result["origQty"]),
            price=float(result.get("price") or 0) or None,
            stop_price=float(result.get("stopPrice") or 0) or None,
            status=result["status"],
            is_futures=is_futures,
            strategy=strategy,
            filled_qty=float(result.get("executedQty", 0)),
            avg_fill_price=avg_price,
        )

    @property
    def open_orders(self) -> Dict[int, Order]:
        return self._open_orders

    def get_open_count(self) -> int:
        return len(self._open_orders)
