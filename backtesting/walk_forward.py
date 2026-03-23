"""
Walk-Forward Testing Framework — anti-overfitting backtesting.

Method:
  1. Split historical data into sequential rolling windows
  2. Optimize strategy parameters on TRAINING window (in-sample)
  3. Validate on TEST window (out-of-sample) — never seen during optimization
  4. Roll forward, repeat
  5. Report % of test windows profitable → proof of real edge

Target: >65% of test windows profitable = strategy has genuine edge.
If in-sample is great but out-of-sample is bad → overfit, don't trade live.
"""

import logging
import pandas as pd
import numpy as np
from typing import Callable, Dict, List, Tuple, Any
from backtesting.backtest_engine import BacktestEngine, BacktestResult

logger = logging.getLogger(__name__)


class WalkForwardResult:
    def __init__(self, windows: List[Dict]):
        self.windows = windows

    @property
    def profitable_windows_pct(self) -> float:
        if not self.windows:
            return 0.0
        profitable = sum(1 for w in self.windows if w["test_return_pct"] > 0)
        return profitable / len(self.windows) * 100

    @property
    def avg_test_return_pct(self) -> float:
        if not self.windows:
            return 0.0
        return np.mean([w["test_return_pct"] for w in self.windows])

    @property
    def avg_train_return_pct(self) -> float:
        if not self.windows:
            return 0.0
        return np.mean([w["train_return_pct"] for w in self.windows])

    @property
    def overfitting_ratio(self) -> float:
        """
        Ratio of test/train returns. Healthy = >0.5 (test at least 50% of train).
        <0.3 = likely overfit.
        """
        train = self.avg_train_return_pct
        if train <= 0:
            return 0.0
        return self.avg_test_return_pct / train

    def print_report(self):
        print(f"\n{'='*60}")
        print("  Walk-Forward Analysis Report")
        print(f"{'='*60}")
        print(f"  Total Windows:        {len(self.windows)}")
        print(f"  Profitable Windows:   {self.profitable_windows_pct:.1f}%  (target >65%)")
        print(f"  Avg Train Return:     {self.avg_train_return_pct:+.1f}%")
        print(f"  Avg Test Return:      {self.avg_test_return_pct:+.1f}%")
        print(f"  Overfitting Ratio:    {self.overfitting_ratio:.2f}  (healthy >0.5)")
        print(f"\n  {'Window':<8} {'Train Start':<14} {'Test Start':<14} {'Train%':>8} {'Test%':>8} {'Best Params'}")
        print(f"  {'-'*80}")
        for i, w in enumerate(self.windows):
            print(
                f"  {i+1:<8} {str(w['train_start'])[:10]:<14} {str(w['test_start'])[:10]:<14} "
                f"{w['train_return_pct']:>7.1f}% {w['test_return_pct']:>7.1f}%  {w['best_params']}"
            )
        verdict = "PASS — Strategy has genuine edge" if self.profitable_windows_pct >= 65 else \
                  "FAIL — Strategy may be overfit, do NOT trade live"
        print(f"\n  Verdict: {verdict}")
        print(f"{'='*60}\n")


class WalkForwardOptimizer:
    """
    Runs walk-forward optimization over a parameter grid.

    Args:
        train_size:   Number of candles per training window
        test_size:    Number of candles per test window
        step_size:    How many candles to slide the window forward each iteration
        param_grid:   Dict of {param_name: [value1, value2, ...]} to search
        metric:       Optimization metric ("total_return_pct", "sharpe_ratio", "profit_factor")
    """

    def __init__(
        self,
        train_size: int = 5000,
        test_size: int = 1500,
        step_size: int = 1500,
        metric: str = "total_return_pct",
    ):
        self.train_size = train_size
        self.test_size = test_size
        self.step_size = step_size
        self.metric = metric

    def run(
        self,
        symbol: str,
        interval: str,
        df: pd.DataFrame,
        signal_factory: Callable[[Dict], Callable],
        param_grid: Dict[str, List[Any]],
        leverage: int = 1,
        take_profit_pct: float = 1.0,
        stop_loss_pct: float = 0.4,
        initial_capital: float = 1000.0,
    ) -> WalkForwardResult:
        """
        Run walk-forward optimization.

        signal_factory: function(params_dict) -> signal_fn(df) -> "LONG"|"SHORT"|"NONE"
        """
        all_params = self._expand_grid(param_grid)
        windows = []
        n = len(df)
        start = 0

        while start + self.train_size + self.test_size <= n:
            train_df = df.iloc[start:start + self.train_size]
            test_df = df.iloc[start + self.train_size:start + self.train_size + self.test_size]

            # Optimize on training window
            best_params, train_return = self._optimize(
                symbol, interval, train_df, signal_factory, all_params,
                leverage, take_profit_pct, stop_loss_pct, initial_capital
            )

            # Validate on test window (out-of-sample)
            test_signal = signal_factory(best_params)
            engine = BacktestEngine(initial_capital=initial_capital)
            engine.load_data(symbol, interval, test_df)
            test_result = engine.run(
                symbol, interval, test_signal,
                leverage=leverage,
                take_profit_pct=take_profit_pct,
                stop_loss_pct=stop_loss_pct,
            )
            test_return = test_result.summary().get("total_return_pct", 0.0)

            windows.append({
                "train_start": train_df.index[0],
                "test_start": test_df.index[0],
                "train_return_pct": train_return,
                "test_return_pct": test_return,
                "best_params": best_params,
            })

            logger.info(
                "WFA window %d: train=%.1f%% test=%.1f%% params=%s",
                len(windows), train_return, test_return, best_params,
            )
            start += self.step_size

        return WalkForwardResult(windows)

    def _optimize(
        self,
        symbol: str,
        interval: str,
        train_df: pd.DataFrame,
        signal_factory: Callable,
        all_params: List[Dict],
        leverage: int,
        tp_pct: float,
        sl_pct: float,
        capital: float,
    ) -> Tuple[Dict, float]:
        """Grid search over parameter combinations on training data."""
        best_metric = -np.inf
        best_params = all_params[0] if all_params else {}

        for params in all_params:
            try:
                signal_fn = signal_factory(params)
                engine = BacktestEngine(initial_capital=capital)
                engine.load_data(symbol, interval, train_df)
                result = engine.run(symbol, interval, signal_fn,
                                    leverage=leverage, take_profit_pct=tp_pct, stop_loss_pct=sl_pct)
                summary = result.summary()
                metric_val = summary.get(self.metric, -np.inf)
                if metric_val > best_metric:
                    best_metric = metric_val
                    best_params = params
            except Exception as e:
                logger.debug("Param set %s failed: %s", params, e)

        return best_params, best_metric

    @staticmethod
    def _expand_grid(param_grid: Dict[str, List[Any]]) -> List[Dict]:
        """Expand parameter grid into all combinations."""
        import itertools
        if not param_grid:
            return [{}]
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        return [dict(zip(keys, combo)) for combo in itertools.product(*values)]
