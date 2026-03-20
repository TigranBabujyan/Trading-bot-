"""
CLI dashboard showing live equity, open positions, and strategy stats.
Refreshes every N seconds using ANSI escape codes.
"""

import os
import sys
import asyncio
import logging
from datetime import datetime
from typing import List
from tabulate import tabulate
from colorama import Fore, Style, init as colorama_init
from core.portfolio import Portfolio
from core.exchange import ExchangeClient
import config

colorama_init(autoreset=True)
logger = logging.getLogger(__name__)


class Dashboard:
    def __init__(self, portfolio: Portfolio, exchange: ExchangeClient):
        self.portfolio = portfolio
        self.exchange = exchange
        self._refresh_interval = config.DASHBOARD_REFRESH_SECONDS

    async def run(self):
        """Continuously render dashboard until interrupted."""
        while True:
            try:
                self._render()
            except Exception as e:
                logger.debug("Dashboard render error: %s", e)
            await asyncio.sleep(self._refresh_interval)

    def _render(self):
        """Clear screen and print current state."""
        os.system("clear" if os.name == "posix" else "cls")
        stats = self.portfolio.get_stats()
        equity = stats.get("current_equity", 0)
        daily_pnl = stats.get("daily_pnl_pct", 0)
        monthly_pnl = stats.get("monthly_pnl_pct", 0)
        drawdown = stats.get("drawdown_pct", 0)

        # Header
        print(f"{Fore.CYAN}{'='*60}")
        print(f"  BINANCE TRADING BOT  |  {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC")
        print(f"{'='*60}{Style.RESET_ALL}")

        # Equity & PnL
        daily_color = Fore.GREEN if daily_pnl >= 0 else Fore.RED
        monthly_color = Fore.GREEN if monthly_pnl >= 0 else Fore.RED
        dd_color = Fore.GREEN if drawdown < 5 else (Fore.YELLOW if drawdown < 10 else Fore.RED)

        print(f"\n  Equity:       {Fore.WHITE}${equity:,.2f} USDT{Style.RESET_ALL}")
        print(f"  Daily PnL:    {daily_color}{daily_pnl:+.2f}%{Style.RESET_ALL}")
        print(f"  Monthly PnL:  {monthly_color}{monthly_pnl:+.2f}%{Style.RESET_ALL}")
        print(f"  Drawdown:     {dd_color}{drawdown:.1f}%{Style.RESET_ALL}")

        # Trade stats
        print(f"\n{Fore.CYAN}  Trade Statistics{Style.RESET_ALL}")
        print(f"  Total Trades:  {stats.get('total_trades', 0)}")
        print(f"  Win Rate:      {stats.get('win_rate_pct', 0):.1f}%")
        print(f"  Total PnL:     ${stats.get('total_pnl_usdt', 0):+,.2f} USDT")

        # Open positions
        try:
            positions = self.exchange.get_all_futures_positions()
            if positions:
                print(f"\n{Fore.CYAN}  Open Positions ({len(positions)}){Style.RESET_ALL}")
                table_data = []
                for p in positions:
                    pnl = float(p.get("unrealizedProfit", 0))
                    pnl_color = Fore.GREEN if pnl >= 0 else Fore.RED
                    table_data.append([
                        p["symbol"],
                        float(p["positionAmt"]),
                        float(p["entryPrice"]),
                        float(p["markPrice"]),
                        f"{pnl_color}{pnl:+.2f}{Style.RESET_ALL}",
                        f"{float(p['leverage'])}x",
                    ])
                print(tabulate(
                    table_data,
                    headers=["Symbol", "Qty", "Entry", "Mark", "uPnL", "Lev"],
                    tablefmt="simple",
                    floatfmt=".4f",
                ))
            else:
                print(f"\n  {Fore.YELLOW}No open positions{Style.RESET_ALL}")
        except Exception:
            pass

        print(f"\n{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        print(f"  Press Ctrl+C to stop\n")
