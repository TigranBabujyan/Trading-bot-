"""
Performance metrics calculator for backtesting results.
"""

import numpy as np
import pandas as pd
from typing import List, Dict


class PerformanceMetrics:

    @staticmethod
    def calculate(trades, equity_curve: List[float], initial_capital: float, final_capital: float) -> Dict:
        if not trades:
            return {"error": "No trades"}

        pnls = [t.pnl_usdt for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        total_return_pct = (final_capital - initial_capital) / initial_capital * 100

        # Monthly return (annualized from total)
        n_trades = len(trades)
        if n_trades >= 2:
            first_time = trades[0].entry_time
            last_time = trades[-1].exit_time
            if hasattr(first_time, 'timestamp') and hasattr(last_time, 'timestamp'):
                days = max((last_time - first_time).days, 1)
                monthly_factor = 30 / days
                monthly_return_pct = ((1 + total_return_pct / 100) ** monthly_factor - 1) * 100
            else:
                monthly_return_pct = total_return_pct / max(n_trades / 20, 1)
        else:
            monthly_return_pct = 0.0

        # Max drawdown from equity curve
        equity_arr = np.array(equity_curve)
        running_max = np.maximum.accumulate(equity_arr)
        drawdown = (running_max - equity_arr) / running_max * 100
        max_drawdown_pct = float(np.max(drawdown))

        # Sharpe ratio (simplified, annualized)
        returns = np.diff(equity_arr) / equity_arr[:-1]
        sharpe = (np.mean(returns) / np.std(returns) * np.sqrt(365 * 24)) if np.std(returns) > 0 else 0.0

        # Sortino ratio
        downside_returns = returns[returns < 0]
        sortino = (np.mean(returns) / np.std(downside_returns) * np.sqrt(365 * 24)) if len(downside_returns) > 0 and np.std(downside_returns) > 0 else 0.0

        # Profit factor
        gross_profit = sum(wins) if wins else 0
        gross_loss = abs(sum(losses)) if losses else 0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        return {
            "total_trades": n_trades,
            "wins": len(wins),
            "losses": len(losses),
            "win_rate_pct": round(len(wins) / n_trades * 100, 1),
            "total_pnl_usdt": round(sum(pnls), 2),
            "total_return_pct": round(total_return_pct, 1),
            "monthly_return_pct": round(monthly_return_pct, 1),
            "max_drawdown_pct": round(max_drawdown_pct, 1),
            "sharpe_ratio": round(float(sharpe), 2),
            "sortino_ratio": round(float(sortino), 2),
            "profit_factor": round(profit_factor, 2),
            "avg_win_usdt": round(np.mean(wins), 2) if wins else 0,
            "avg_loss_usdt": round(np.mean(losses), 2) if losses else 0,
            "avg_risk_reward": round(abs(np.mean(wins) / np.mean(losses)), 2) if wins and losses else 0,
        }
