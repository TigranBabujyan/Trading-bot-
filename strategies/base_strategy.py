"""
Abstract base class for all trading strategies.
"""

from abc import ABC, abstractmethod
import logging
import pandas as pd
from typing import Optional
from core.order_manager import OrderManager
from risk.risk_manager import RiskManager
from core.portfolio import Portfolio

logger = logging.getLogger(__name__)


class Signal:
    LONG = "LONG"
    SHORT = "SHORT"
    CLOSE_LONG = "CLOSE_LONG"
    CLOSE_SHORT = "CLOSE_SHORT"
    NONE = "NONE"


class BaseStrategy(ABC):
    """Base class all strategies inherit from."""

    name: str = "base"

    def __init__(
        self,
        order_manager: OrderManager,
        risk_manager: RiskManager,
        portfolio: Portfolio,
    ):
        self.order_manager = order_manager
        self.risk_manager = risk_manager
        self.portfolio = portfolio
        self._open_positions: dict = {}  # symbol -> entry info

    @abstractmethod
    def generate_signal(self, symbol: str, df: pd.DataFrame) -> str:
        """Analyze candle data and return a Signal constant."""

    @abstractmethod
    async def on_candle(self, symbol: str, interval: str, df: pd.DataFrame):
        """Called on each closed candle. Main strategy loop."""

    def is_in_position(self, symbol: str) -> bool:
        return symbol in self._open_positions

    def record_entry(self, symbol: str, side: str, entry_price: float, quantity: float):
        self._open_positions[symbol] = {
            "side": side,
            "entry_price": entry_price,
            "quantity": quantity,
        }
        self.risk_manager.on_position_opened()
        logger.info("[%s] Entered %s %s @ %.4f qty=%.4f",
                   self.name, side, symbol, entry_price, quantity)

    def record_exit(self, symbol: str, exit_price: float):
        pos = self._open_positions.pop(symbol, None)
        if pos:
            self.risk_manager.on_position_closed()
            self.portfolio.record_trade(
                symbol=symbol,
                strategy=self.name,
                side=pos["side"],
                entry_price=pos["entry_price"],
                exit_price=exit_price,
                quantity=pos["quantity"],
                opened_at=pos.get("opened_at"),
            )
            logger.info("[%s] Exited %s @ %.4f", self.name, symbol, exit_price)
