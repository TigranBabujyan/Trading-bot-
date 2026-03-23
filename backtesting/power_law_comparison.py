"""
Power Law vs Normal Distribution Comparison Module.

Runs the same historical OHLCV data through both modes and produces a
detailed comparison report.

Key metric — Persistence Factor:
  Shows how a low win rate in Power Law mode can outperform a high win rate
  in Normal mode when the top 6% of trades generate extreme returns.

  Persistence Factor = (PL_total_return) / (ND_total_return)
  If PF > 1 → Power Law mode won despite lower win rate

Usage:
    from backtesting.power_law_comparison import PowerLawComparison
    comp = PowerLawComparison(df, initial_capital=1000)
    comp.run()
    comp.print_report()
"""

import numpy as np
import pandas as pd
from typing import List, Callable, Dict, Tuple
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


# ─── Normal Distribution Mode (existing strategy logic) ───────────────────────

def normal_signal_fn(df: pd.DataFrame) -> str:
    """
    Normal mode: RSI+MACD with fixed TP/SL (consistent, rule-based).
    Aims for 60–70% win rate with 1:2 risk:reward.
    """
    from indicators.technical import rsi, macd
    from indicators.volume import volume_spike

    if len(df) < 30:
        return "NONE"

    rsi_s = rsi(df, 14)
    macd_df = macd(df, 12, 26, 9)
    vol = volume_spike(df, multiplier=1.5)

    last_rsi = rsi_s.iloc[-1]
    prev_hist = macd_df["histogram"].iloc[-2]
    curr_hist = macd_df["histogram"].iloc[-1]
    has_vol = vol.iloc[-1]

    if pd.isna(last_rsi) or pd.isna(curr_hist):
        return "NONE"

    if last_rsi < 35 and prev_hist < 0 < curr_hist and has_vol:
        return "LONG"
    if last_rsi > 65 and prev_hist > 0 > curr_hist and has_vol:
        return "SHORT"
    return "NONE"


def power_law_signal_fn(df: pd.DataFrame) -> str:
    """
    Power Law mode: wide-net entry, no TP, dynamic trail stop.
    Aims for 10–20% win rate but catches outlier moves.
    """
    from indicators.technical import rsi, macd, bollinger_bands
    from indicators.volume import relative_volume

    if len(df) < 30:
        return "NONE"

    rsi_s = rsi(df, 14)
    macd_df = macd(df, 12, 26, 9)
    bb = bollinger_bands(df, 20, 2.0)
    rel_vol = relative_volume(df, 20).iloc[-1]

    last_rsi = rsi_s.iloc[-1]
    macd_hist = macd_df["histogram"].iloc[-1]
    prev_hist = macd_df["histogram"].iloc[-2]
    price = float(df["close"].iloc[-1])
    upper_bb = float(bb["upper"].iloc[-1])
    lower_bb = float(bb["lower"].iloc[-1])

    if pd.isna(last_rsi) or pd.isna(macd_hist):
        return "NONE"

    long_signals = (
        int(last_rsi < 40) +
        int(prev_hist < 0 < macd_hist) +
        int(rel_vol > 1.3) +
        int(price > upper_bb * 0.998)
    )
    short_signals = (
        int(last_rsi > 60) +
        int(prev_hist > 0 > macd_hist) +
        int(rel_vol > 1.3) +
        int(price < lower_bb * 1.002)
    )

    if long_signals >= 2:
        return "LONG"
    if short_signals >= 2:
        return "SHORT"
    return "NONE"


# ─── Simulation Engine ────────────────────────────────────────────────────────

@dataclass
class SimTrade:
    side: str
    entry_price: float
    exit_price: float
    entry_idx: int
    exit_idx: int
    pnl_pct: float
    pnl_usdt: float
    mode: str


@dataclass
class SimResult:
    mode: str
    trades: List[SimTrade] = field(default_factory=list)
    equity_curve: List[float] = field(default_factory=list)
    initial_capital: float = 1000.0

    @property
    def final_capital(self) -> float:
        return self.equity_curve[-1] if self.equity_curve else self.initial_capital

    @property
    def total_return_pct(self) -> float:
        return (self.final_capital - self.initial_capital) / self.initial_capital * 100

    @property
    def win_rate_pct(self) -> float:
        if not self.trades:
            return 0.0
        wins = sum(1 for t in self.trades if t.pnl_usdt > 0)
        return wins / len(self.trades) * 100

    @property
    def avg_win_pct(self) -> float:
        wins = [t.pnl_pct for t in self.trades if t.pnl_pct > 0]
        return float(np.mean(wins)) if wins else 0.0

    @property
    def avg_loss_pct(self) -> float:
        losses = [t.pnl_pct for t in self.trades if t.pnl_pct <= 0]
        return float(np.mean(losses)) if losses else 0.0

    @property
    def max_drawdown_pct(self) -> float:
        if len(self.equity_curve) < 2:
            return 0.0
        eq = np.array(self.equity_curve)
        peak = np.maximum.accumulate(eq)
        dd = (peak - eq) / peak * 100
        return float(np.max(dd))

    @property
    def top_6pct_contribution(self) -> float:
        """What % of total profit comes from the top 6% of winning trades?"""
        if not self.trades:
            return 0.0
        pnls = sorted([t.pnl_usdt for t in self.trades if t.pnl_usdt > 0], reverse=True)
        top_n = max(1, int(len(self.trades) * 0.06))
        top_pnl = sum(pnls[:top_n])
        total_pnl = sum(p for p in pnls if p > 0)
        return (top_pnl / total_pnl * 100) if total_pnl > 0 else 0.0

    @property
    def persistence_factor_components(self) -> dict:
        """Raw data for Persistence Factor calculation."""
        return {
            "win_rate": self.win_rate_pct,
            "avg_win_pct": self.avg_win_pct,
            "avg_loss_pct": self.avg_loss_pct,
            "top_6pct_contribution": self.top_6pct_contribution,
            "total_return_pct": self.total_return_pct,
        }


def _simulate(
    df: pd.DataFrame,
    signal_fn: Callable,
    mode: str,
    initial_capital: float,
    leverage: int,
    stop_loss_pct: float,
    take_profit_pct: float,  # 0 = uncapped (power law mode)
    trail_pct: float,
    risk_per_trade_pct: float,
    warmup: int = 50,
) -> SimResult:
    """Core simulation loop shared by both modes."""
    result = SimResult(mode=mode, initial_capital=initial_capital)
    capital = initial_capital
    result.equity_curve.append(capital)

    position = None
    peak_price = None

    for i in range(warmup, len(df)):
        window = df.iloc[:i + 1]
        current = window.iloc[-1]
        price = float(current["close"])
        high = float(current["high"])
        low = float(current["low"])

        # Manage open position
        if position is not None:
            if position["side"] == "LONG":
                if peak_price is None or price > peak_price:
                    peak_price = price
                trail_stop = peak_price * (1 - trail_pct / 100) if peak_price else None
                sl_triggered = low <= position["sl"]
                tp_triggered = (take_profit_pct > 0) and (high >= position["tp"])
                trail_triggered = trail_stop and price <= trail_stop

                if sl_triggered or tp_triggered or trail_triggered:
                    if sl_triggered:
                        exit_price = position["sl"]
                    elif tp_triggered:
                        exit_price = position["tp"]
                    else:
                        exit_price = trail_stop
                    pnl_pct = (exit_price - position["entry"]) / position["entry"] * leverage * 100
                    pnl_usdt = capital * (risk_per_trade_pct / 100) / (stop_loss_pct / 100) * (pnl_pct / 100)
                    capital += pnl_usdt
                    capital -= capital * 0.0004  # Commission
                    capital = max(capital, 0)
                    result.trades.append(SimTrade(
                        side="LONG", entry_price=position["entry"], exit_price=exit_price,
                        entry_idx=position["idx"], exit_idx=i,
                        pnl_pct=round(pnl_pct, 2), pnl_usdt=round(pnl_usdt, 2), mode=mode,
                    ))
                    position = None
                    peak_price = None

            else:  # SHORT
                if peak_price is None or price < peak_price:
                    peak_price = price
                trail_stop = peak_price * (1 + trail_pct / 100) if peak_price else None
                sl_triggered = high >= position["sl"]
                tp_triggered = (take_profit_pct > 0) and (low <= position["tp"])
                trail_triggered = trail_stop and price >= trail_stop

                if sl_triggered or tp_triggered or trail_triggered:
                    if sl_triggered:
                        exit_price = position["sl"]
                    elif tp_triggered:
                        exit_price = position["tp"]
                    else:
                        exit_price = trail_stop
                    pnl_pct = (position["entry"] - exit_price) / position["entry"] * leverage * 100
                    pnl_usdt = capital * (risk_per_trade_pct / 100) / (stop_loss_pct / 100) * (pnl_pct / 100)
                    capital += pnl_usdt
                    capital -= capital * 0.0004
                    capital = max(capital, 0)
                    result.trades.append(SimTrade(
                        side="SHORT", entry_price=position["entry"], exit_price=exit_price,
                        entry_idx=position["idx"], exit_idx=i,
                        pnl_pct=round(pnl_pct, 2), pnl_usdt=round(pnl_usdt, 2), mode=mode,
                    ))
                    position = None
                    peak_price = None

        # New entry signal
        if position is None:
            signal = signal_fn(window)
            if signal == "LONG":
                sl = price * (1 - stop_loss_pct / 100)
                tp = price * (1 + take_profit_pct / 100) if take_profit_pct > 0 else float("inf")
                position = {"side": "LONG", "entry": price, "sl": sl, "tp": tp, "idx": i}
                peak_price = price
            elif signal == "SHORT":
                sl = price * (1 + stop_loss_pct / 100)
                tp = price * (1 - take_profit_pct / 100) if take_profit_pct > 0 else 0.0
                position = {"side": "SHORT", "entry": price, "sl": sl, "tp": tp, "idx": i}
                peak_price = price

        result.equity_curve.append(capital)

    return result


# ─── Main Comparison Class ────────────────────────────────────────────────────

class PowerLawComparison:
    """
    Runs Normal Distribution mode vs Power Law mode on the same historical data
    and produces a detailed comparison with Persistence Factor.
    """

    def __init__(self, df: pd.DataFrame, initial_capital: float = 1000.0):
        self.df = df
        self.initial_capital = initial_capital
        self._normal: SimResult = None
        self._power_law: SimResult = None

    def run(self):
        """Execute both simulations."""
        logger.info("Running Normal Distribution mode simulation...")
        self._normal = _simulate(
            df=self.df,
            signal_fn=normal_signal_fn,
            mode="Normal Distribution",
            initial_capital=self.initial_capital,
            leverage=10,
            stop_loss_pct=0.4,
            take_profit_pct=1.0,   # Fixed TP: 1% (consistent returns)
            trail_pct=0.4,
            risk_per_trade_pct=1.5,
        )

        logger.info("Running Power Law mode simulation...")
        self._power_law = _simulate(
            df=self.df,
            signal_fn=power_law_signal_fn,
            mode="Power Law",
            initial_capital=self.initial_capital,
            leverage=5,
            stop_loss_pct=0.5,
            take_profit_pct=0,     # NO TP — let winners run forever
            trail_pct=2.5,         # Wide trail to survive volatility
            risk_per_trade_pct=0.5,  # Tiny risk per trade
        )
        logger.info("Simulations complete.")

    def persistence_factor(self) -> float:
        """
        Persistence Factor: ratio of Power Law total return to Normal total return.
        PF > 1 means Power Law won despite lower win rate.
        """
        nd_return = self._normal.total_return_pct if self._normal else 0
        pl_return = self._power_law.total_return_pct if self._power_law else 0
        if nd_return == 0:
            return 0.0
        return pl_return / nd_return

    def print_report(self):
        if not self._normal or not self._power_law:
            print("Run .run() first.")
            return

        nd = self._normal
        pl = self._power_law

        print("\n" + "=" * 70)
        print("  POWER LAW vs NORMAL DISTRIBUTION — COMPARISON REPORT")
        print("=" * 70)

        print(f"\n  {'Metric':<35} {'Normal Dist':>15} {'Power Law':>15}")
        print(f"  {'-'*65}")

        rows = [
            ("Total Trades", len(nd.trades), len(pl.trades)),
            ("Win Rate %", f"{nd.win_rate_pct:.1f}%", f"{pl.win_rate_pct:.1f}%"),
            ("Avg Win %", f"{nd.avg_win_pct:.2f}%", f"{pl.avg_win_pct:.2f}%"),
            ("Avg Loss %", f"{nd.avg_loss_pct:.2f}%", f"{pl.avg_loss_pct:.2f}%"),
            ("Total Return %", f"{nd.total_return_pct:.1f}%", f"{pl.total_return_pct:.1f}%"),
            ("Final Capital $", f"${nd.final_capital:.2f}", f"${pl.final_capital:.2f}"),
            ("Max Drawdown %", f"{nd.max_drawdown_pct:.1f}%", f"{pl.max_drawdown_pct:.1f}%"),
            ("Top 6% Trade Contrib.", f"{nd.top_6pct_contribution:.1f}%", f"{pl.top_6pct_contribution:.1f}%"),
        ]

        for row in rows:
            print(f"  {row[0]:<35} {str(row[1]):>15} {str(row[2]):>15}")

        pf = self.persistence_factor()
        winner = "Power Law" if pf >= 1 else "Normal Distribution"
        print(f"\n  {'─'*65}")
        print(f"  Persistence Factor:               {pf:.2f}x")
        print(f"  ({winner} mode outperformed)")

        print(f"""
  KEY INSIGHT — Why a {pl.win_rate_pct:.0f}% win rate can beat {nd.win_rate_pct:.0f}%:
  ─────────────────────────────────────────────────────────────
  Normal Mode:  High win rate ({nd.win_rate_pct:.0f}%) × small avg win ({nd.avg_win_pct:.2f}%)
                = consistent but capped upside

  Power Law:    Low win rate ({pl.win_rate_pct:.0f}%) × massive avg win ({pl.avg_win_pct:.2f}%)
                where top 6% of trades contribute {pl.top_6pct_contribution:.0f}% of all profit

  In power-law markets, the AVERAGE is meaningless.
  The LONG TAIL is where all the money is.
  Persistence (staying in the game) > Precision (being right every time).
""")
        print("=" * 70 + "\n")

    @property
    def normal_result(self) -> SimResult:
        return self._normal

    @property
    def power_law_result(self) -> SimResult:
        return self._power_law
