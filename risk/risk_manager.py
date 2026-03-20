"""
Risk Manager: controls position sizing, drawdown limits, and kill-switch logic.
All trade signals must pass through the risk manager before execution.
"""

import logging
from typing import Optional
from datetime import datetime
from core.portfolio import Portfolio
import config

logger = logging.getLogger(__name__)


class TradingHalted(Exception):
    """Raised when trading is halted due to risk limits."""


class RiskManager:
    """
    Enforces:
    - Max risk per trade (% of equity)
    - Max concurrent open positions
    - Daily loss limit (pause trading)
    - Max drawdown (stop all trading)
    - Max capital on leverage at once
    """

    def __init__(self, portfolio: Portfolio):
        self.portfolio = portfolio
        self._trading_paused = False
        self._pause_reason = ""
        self._trading_halted = False
        self._halt_reason = ""
        self._open_position_count = 0

    # ─── Gate Check ────────────────────────────────────────────────────────────

    def check_can_trade(self) -> bool:
        """Returns True if a new trade is allowed. Raises TradingHalted if halted."""
        if self._trading_halted:
            raise TradingHalted(f"Trading HALTED: {self._halt_reason}")

        if self._trading_paused:
            logger.warning("Trading paused: %s", self._pause_reason)
            return False

        # Check concurrent positions
        if self._open_position_count >= config.RISK_CONFIG["max_concurrent_positions"]:
            logger.info("Max concurrent positions reached (%d). Skipping trade.",
                        config.RISK_CONFIG["max_concurrent_positions"])
            return False

        # Check daily loss limit
        daily_pnl = self.portfolio.get_daily_pnl_pct()
        if daily_pnl <= -config.RISK_CONFIG["daily_loss_limit_pct"]:
            self._pause_trading(
                f"Daily loss limit reached: {daily_pnl:.1f}% (limit: -{config.RISK_CONFIG['daily_loss_limit_pct']}%)"
            )
            return False

        # Check max drawdown
        drawdown = self.portfolio.get_drawdown_pct()
        if drawdown >= config.RISK_CONFIG["max_drawdown_pct"]:
            self._halt_trading(
                f"Max drawdown reached: {drawdown:.1f}% (limit: {config.RISK_CONFIG['max_drawdown_pct']}%)"
            )
            raise TradingHalted(self._halt_reason)

        return True

    # ─── Position Sizing ───────────────────────────────────────────────────────

    def calculate_position_size(
        self,
        symbol: str,
        entry_price: float,
        stop_loss_price: float,
        atr_value: Optional[float] = None,
        leverage: int = 1,
    ) -> float:
        """
        Calculate position size in base asset quantity.
        Risk = max_risk_per_trade_pct % of total equity.
        Position size = risk_amount / (entry_price - stop_loss_price)
        """
        equity = self.portfolio.get_total_equity()
        if equity <= 0:
            logger.error("Zero equity — cannot size position")
            return 0.0

        max_risk_usdt = equity * (config.RISK_CONFIG["max_risk_per_trade_pct"] / 100)

        # Use ATR-based stop if provided and tighter
        if atr_value and atr_value > 0:
            atr_stop_distance = atr_value * 1.5
            price_stop_distance = abs(entry_price - stop_loss_price)
            stop_distance = min(atr_stop_distance, price_stop_distance)
        else:
            stop_distance = abs(entry_price - stop_loss_price)

        if stop_distance <= 0:
            logger.warning("Invalid stop distance (entry=%.4f, sl=%.4f)", entry_price, stop_loss_price)
            return 0.0

        # Base position size (without leverage)
        position_size_usdt = max_risk_usdt / (stop_distance / entry_price)

        # Apply leverage cap: never put more than capital_on_leverage_pct * equity in leveraged positions
        if leverage > 1:
            max_leveraged_usdt = equity * (config.RISK_CONFIG["capital_on_leverage_pct"] / 100)
            position_size_usdt = min(position_size_usdt, max_leveraged_usdt)

        quantity = position_size_usdt / entry_price
        logger.debug(
            "Position size: %.4f %s | Risk: %.2f USDT | Stop dist: %.4f",
            quantity, symbol, max_risk_usdt, stop_distance,
        )
        return round(quantity, 4)

    def calculate_grid_allocation(self, symbol: str, grid_levels: int) -> float:
        """Calculate USDT per grid level for grid bot strategy."""
        equity = self.portfolio.get_total_equity()
        total_allocation_pct = config.GRID_BOT_CONFIG["total_investment_pct"] / 100
        total_usdt = equity * total_allocation_pct
        per_level = total_usdt / grid_levels
        return round(per_level, 2)

    # ─── Liquidation Guard ─────────────────────────────────────────────────────

    def is_near_liquidation(
        self, entry_price: float, liquidation_price: float, current_price: float, is_long: bool
    ) -> bool:
        """Returns True if current price is dangerously close to liquidation."""
        buffer_pct = config.RISK_CONFIG["liquidation_buffer_pct"] / 100
        if is_long:
            safe_price = liquidation_price * (1 + buffer_pct)
            return current_price <= safe_price
        else:
            safe_price = liquidation_price * (1 - buffer_pct)
            return current_price >= safe_price

    # ─── State Management ──────────────────────────────────────────────────────

    def on_position_opened(self):
        self._open_position_count += 1

    def on_position_closed(self):
        self._open_position_count = max(0, self._open_position_count - 1)

    def reset_daily_pause(self):
        """Call at start of new trading day to reset daily pause."""
        if self._trading_paused and "Daily loss" in self._pause_reason:
            logger.info("Resetting daily trading pause for new day")
            self._trading_paused = False
            self._pause_reason = ""

    def _pause_trading(self, reason: str):
        self._trading_paused = True
        self._pause_reason = reason
        logger.warning("TRADING PAUSED: %s", reason)

    def _halt_trading(self, reason: str):
        self._trading_halted = True
        self._halt_reason = reason
        logger.critical("TRADING HALTED: %s", reason)

    @property
    def is_paused(self) -> bool:
        return self._trading_paused

    @property
    def is_halted(self) -> bool:
        return self._trading_halted

    @property
    def open_position_count(self) -> int:
        return self._open_position_count
