"""
Portfolio tracker: balance, open positions, equity curve, and PnL calculation.
"""

import logging
from typing import Dict, List, Optional
from datetime import datetime
from dataclasses import dataclass, field
from core.exchange import ExchangeClient

logger = logging.getLogger(__name__)


@dataclass
class TradeRecord:
    symbol: str
    strategy: str
    side: str
    entry_price: float
    exit_price: float
    quantity: float
    pnl_usdt: float
    pnl_pct: float
    opened_at: datetime
    closed_at: datetime = field(default_factory=datetime.utcnow)


class Portfolio:
    """Tracks equity, daily PnL, drawdown, and trade history."""

    def __init__(self, exchange: ExchangeClient, initial_capital: float = 0.0):
        self.exchange = exchange
        self._initial_capital = initial_capital
        self._peak_equity = initial_capital
        self._trade_history: List[TradeRecord] = []
        self._daily_pnl: Dict[str, float] = {}  # date_str -> PnL USDT
        self._equity_curve: List[Dict] = []

    # ─── Balance & Equity ──────────────────────────────────────────────────────

    def get_futures_usdt_balance(self) -> float:
        """Available USDT balance in futures wallet."""
        try:
            balances = self.exchange.get_futures_balance()
            for b in balances:
                if b["asset"] == "USDT":
                    return float(b["availableBalance"])
        except Exception as e:
            logger.error("Failed to get futures balance: %s", e)
        return 0.0

    def get_spot_usdt_balance(self) -> float:
        """Available USDT balance in spot wallet."""
        try:
            account = self.exchange.get_account_balance()
            for b in account.get("balances", []):
                if b["asset"] == "USDT":
                    return float(b["free"])
        except Exception as e:
            logger.error("Failed to get spot balance: %s", e)
        return 0.0

    def get_total_equity(self) -> float:
        """Total account equity: spot USDT + futures wallet balance + unrealized PnL."""
        try:
            futures_balances = self.exchange.get_futures_balance()
            for b in futures_balances:
                if b["asset"] == "USDT":
                    return float(b["balance"]) + float(b.get("crossUnPnl", 0))
        except Exception as e:
            logger.error("Failed to get total equity: %s", e)
        return self.get_spot_usdt_balance()

    def get_drawdown_pct(self) -> float:
        """Current drawdown from peak equity as a percentage."""
        equity = self.get_total_equity()
        if self._peak_equity <= 0:
            return 0.0
        self._peak_equity = max(self._peak_equity, equity)
        drawdown = (self._peak_equity - equity) / self._peak_equity * 100
        return round(drawdown, 2)

    def get_daily_pnl_pct(self) -> float:
        """PnL since start of today as percentage of equity."""
        today = datetime.utcnow().strftime("%Y-%m-%d")
        daily_usdt = self._daily_pnl.get(today, 0.0)
        equity = self.get_total_equity()
        if equity <= 0:
            return 0.0
        return round(daily_usdt / equity * 100, 2)

    def get_monthly_pnl_pct(self) -> float:
        """Cumulative PnL for current calendar month."""
        month_prefix = datetime.utcnow().strftime("%Y-%m")
        monthly_usdt = sum(v for k, v in self._daily_pnl.items() if k.startswith(month_prefix))
        equity = self.get_total_equity()
        if equity <= 0:
            return 0.0
        return round(monthly_usdt / equity * 100, 2)

    # ─── Trade Recording ───────────────────────────────────────────────────────

    def record_trade(
        self,
        symbol: str,
        strategy: str,
        side: str,
        entry_price: float,
        exit_price: float,
        quantity: float,
        opened_at: datetime,
    ):
        """Record a completed trade and update daily PnL."""
        if side == "BUY":
            pnl_usdt = (exit_price - entry_price) * quantity
        else:
            pnl_usdt = (entry_price - exit_price) * quantity

        pnl_pct = (pnl_usdt / (entry_price * quantity)) * 100 if entry_price > 0 else 0.0

        record = TradeRecord(
            symbol=symbol,
            strategy=strategy,
            side=side,
            entry_price=entry_price,
            exit_price=exit_price,
            quantity=quantity,
            pnl_usdt=round(pnl_usdt, 4),
            pnl_pct=round(pnl_pct, 2),
            opened_at=opened_at,
        )
        self._trade_history.append(record)

        today = datetime.utcnow().strftime("%Y-%m-%d")
        self._daily_pnl[today] = self._daily_pnl.get(today, 0.0) + pnl_usdt

        logger.info(
            "Trade recorded: %s %s %s | Entry=%.4f Exit=%.4f PnL=%.4f USDT (%.2f%%)",
            strategy, side, symbol, entry_price, exit_price, pnl_usdt, pnl_pct,
        )
        self._snapshot_equity()

    def _snapshot_equity(self):
        equity = self.get_total_equity()
        self._equity_curve.append({
            "timestamp": datetime.utcnow().isoformat(),
            "equity": equity,
        })
        self._peak_equity = max(self._peak_equity, equity)

    # ─── Statistics ────────────────────────────────────────────────────────────

    def get_stats(self) -> Dict:
        trades = self._trade_history
        if not trades:
            return {"total_trades": 0}

        wins = [t for t in trades if t.pnl_usdt > 0]
        losses = [t for t in trades if t.pnl_usdt <= 0]
        total_pnl = sum(t.pnl_usdt for t in trades)

        return {
            "total_trades": len(trades),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate_pct": round(len(wins) / len(trades) * 100, 1),
            "total_pnl_usdt": round(total_pnl, 2),
            "avg_win_usdt": round(sum(t.pnl_usdt for t in wins) / len(wins), 2) if wins else 0,
            "avg_loss_usdt": round(sum(t.pnl_usdt for t in losses) / len(losses), 2) if losses else 0,
            "daily_pnl_pct": self.get_daily_pnl_pct(),
            "monthly_pnl_pct": self.get_monthly_pnl_pct(),
            "drawdown_pct": self.get_drawdown_pct(),
            "current_equity": self.get_total_equity(),
        }

    @property
    def trade_history(self) -> List[TradeRecord]:
        return self._trade_history

    @property
    def equity_curve(self) -> List[Dict]:
        return self._equity_curve
