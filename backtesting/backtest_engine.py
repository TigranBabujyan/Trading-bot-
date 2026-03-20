"""
Backtesting Engine — replays historical OHLCV data through strategy signal logic.

Usage:
    engine = BacktestEngine(initial_capital=1000)
    engine.load_data("SOLUSDT", "1m", df)
    results = engine.run(MomentumScalper, config_override={...})
    print(results.summary())
"""

import logging
import pandas as pd
import numpy as np
from typing import Type, Dict, Optional, List
from dataclasses import dataclass, field
from datetime import datetime
from backtesting.performance import PerformanceMetrics

logger = logging.getLogger(__name__)


@dataclass
class BacktestTrade:
    symbol: str
    strategy: str
    side: str
    entry_price: float
    exit_price: float
    quantity: float
    entry_time: datetime
    exit_time: datetime
    pnl_usdt: float
    pnl_pct: float
    leverage: int = 1


@dataclass
class BacktestPosition:
    symbol: str
    side: str
    entry_price: float
    quantity: float
    entry_time: datetime
    stop_price: float
    take_profit_price: float
    leverage: int


class BacktestEngine:
    """
    Event-driven backtesting engine.
    Feeds historical candles one at a time into strategy signal logic.
    """

    def __init__(self, initial_capital: float = 1000.0, commission_pct: float = 0.04):
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct  # 0.04% maker + taker typical
        self._data: Dict[str, pd.DataFrame] = {}
        self._trades: List[BacktestTrade] = []
        self._equity_curve: List[float] = []

    def load_data(self, symbol: str, interval: str, df: pd.DataFrame):
        """Load OHLCV data for a symbol."""
        key = f"{symbol}_{interval}"
        self._data[key] = df.copy()
        logger.info("Loaded %d candles for %s %s", len(df), symbol, interval)

    def run(
        self,
        symbol: str,
        interval: str,
        signal_fn,
        leverage: int = 1,
        take_profit_pct: float = 1.0,
        stop_loss_pct: float = 0.4,
        risk_per_trade_pct: float = 1.5,
        warmup_candles: int = 50,
    ) -> "BacktestResult":
        """
        Run backtest for a single symbol/strategy.

        signal_fn: function(df) -> "LONG" | "SHORT" | "NONE"
        """
        key = f"{symbol}_{interval}"
        df = self._data.get(key)
        if df is None:
            raise ValueError(f"No data loaded for {key}")

        capital = self.initial_capital
        position: Optional[BacktestPosition] = None
        self._trades = []
        self._equity_curve = [capital]

        for i in range(warmup_candles, len(df)):
            window = df.iloc[:i + 1]
            current = window.iloc[-1]
            current_price = float(current["close"])
            high = float(current["high"])
            low = float(current["low"])

            # Check if position should be closed first
            if position:
                closed = False
                exit_price = current_price

                if position.side == "BUY":
                    if low <= position.stop_price:
                        exit_price = position.stop_price
                        closed = True
                    elif high >= position.take_profit_price:
                        exit_price = position.take_profit_price
                        closed = True
                else:  # SHORT
                    if high >= position.stop_price:
                        exit_price = position.stop_price
                        closed = True
                    elif low <= position.take_profit_price:
                        exit_price = position.take_profit_price
                        closed = True

                if closed:
                    trade = self._close_position(position, exit_price, current["name"] if hasattr(current, 'name') else window.index[-1])
                    self._trades.append(trade)
                    commission = trade.pnl_usdt * (self.commission_pct / 100) * 2
                    capital += trade.pnl_usdt - commission
                    position = None
                    self._equity_curve.append(capital)
                    continue

            # Generate new signal if not in position
            if position is None:
                signal = signal_fn(window)
                if signal in ("LONG", "SHORT"):
                    risk_usdt = capital * (risk_per_trade_pct / 100)
                    sl_distance_pct = stop_loss_pct / 100
                    position_usdt = risk_usdt / sl_distance_pct

                    # Cap by leverage
                    max_position = capital * leverage
                    position_usdt = min(position_usdt, max_position)

                    quantity = position_usdt / current_price
                    commission_cost = position_usdt * (self.commission_pct / 100)
                    capital -= commission_cost

                    if signal == "LONG":
                        sl_price = current_price * (1 - stop_loss_pct / 100)
                        tp_price = current_price * (1 + take_profit_pct / 100)
                    else:
                        sl_price = current_price * (1 + stop_loss_pct / 100)
                        tp_price = current_price * (1 - take_profit_pct / 100)

                    position = BacktestPosition(
                        symbol=symbol,
                        side=signal,
                        entry_price=current_price,
                        quantity=quantity,
                        entry_time=window.index[-1],
                        stop_price=sl_price,
                        take_profit_price=tp_price,
                        leverage=leverage,
                    )

            self._equity_curve.append(capital)

        # Close any remaining open position at end
        if position:
            final_price = float(df["close"].iloc[-1])
            trade = self._close_position(position, final_price, df.index[-1])
            self._trades.append(trade)
            commission = trade.pnl_usdt * (self.commission_pct / 100) * 2
            capital += trade.pnl_usdt - commission

        return BacktestResult(
            symbol=symbol,
            interval=interval,
            initial_capital=self.initial_capital,
            final_capital=capital,
            trades=self._trades,
            equity_curve=self._equity_curve,
        )

    def _close_position(
        self, position: BacktestPosition, exit_price: float, exit_time
    ) -> BacktestTrade:
        if position.side == "LONG":
            pnl_usdt = (exit_price - position.entry_price) * position.quantity * position.leverage
        else:
            pnl_usdt = (position.entry_price - exit_price) * position.quantity * position.leverage

        pnl_pct = pnl_usdt / (position.entry_price * position.quantity) * 100

        return BacktestTrade(
            symbol=position.symbol,
            strategy="backtest",
            side=position.side,
            entry_price=position.entry_price,
            exit_price=exit_price,
            quantity=position.quantity,
            entry_time=position.entry_time,
            exit_time=exit_time,
            pnl_usdt=round(pnl_usdt, 4),
            pnl_pct=round(pnl_pct, 2),
            leverage=position.leverage,
        )


@dataclass
class BacktestResult:
    symbol: str
    interval: str
    initial_capital: float
    final_capital: float
    trades: List[BacktestTrade]
    equity_curve: List[float]

    def summary(self) -> Dict:
        return PerformanceMetrics.calculate(
            self.trades, self.equity_curve, self.initial_capital, self.final_capital
        )

    def print_summary(self):
        s = self.summary()
        print(f"\n{'='*50}")
        print(f"  Backtest Results: {self.symbol} {self.interval}")
        print(f"{'='*50}")
        print(f"  Initial Capital:  ${self.initial_capital:,.2f}")
        print(f"  Final Capital:    ${self.final_capital:,.2f}")
        print(f"  Total Return:     {s['total_return_pct']:.1f}%")
        print(f"  Monthly Return:   {s['monthly_return_pct']:.1f}% (avg)")
        print(f"  Total Trades:     {s['total_trades']}")
        print(f"  Win Rate:         {s['win_rate_pct']:.1f}%")
        print(f"  Max Drawdown:     {s['max_drawdown_pct']:.1f}%")
        print(f"  Sharpe Ratio:     {s['sharpe_ratio']:.2f}")
        print(f"  Profit Factor:    {s['profit_factor']:.2f}")
        print(f"{'='*50}\n")
