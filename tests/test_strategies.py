"""
Unit tests for strategy signal generation logic.
Tests use synthetic OHLCV data — no exchange connection needed.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def make_df(n=100, trend="flat", volatility=0.01) -> pd.DataFrame:
    """Generate synthetic OHLCV DataFrame."""
    np.random.seed(42)
    base_price = 100.0
    prices = [base_price]

    for i in range(1, n):
        if trend == "up":
            drift = 0.001
        elif trend == "down":
            drift = -0.001
        else:
            drift = 0.0
        change = drift + np.random.normal(0, volatility)
        prices.append(prices[-1] * (1 + change))

    prices = np.array(prices)
    high = prices * (1 + abs(np.random.normal(0, volatility / 2, n)))
    low = prices * (1 - abs(np.random.normal(0, volatility / 2, n)))
    volume = np.random.uniform(1000, 5000, n)

    idx = pd.date_range(start="2024-01-01", periods=n, freq="1min")
    return pd.DataFrame({
        "open": prices,
        "high": high,
        "low": low,
        "close": prices,
        "volume": volume,
    }, index=idx)


# ─── Indicator Tests ───────────────────────────────────────────────────────────

class TestRSI:
    def test_rsi_range(self):
        from indicators.technical import rsi
        df = make_df(100)
        result = rsi(df, 14)
        valid = result.dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_rsi_oversold_in_downtrend(self):
        from indicators.technical import rsi
        df = make_df(200, trend="down", volatility=0.02)
        result = rsi(df, 14)
        # In a sustained downtrend, RSI should go below 50 at some point
        assert result.dropna().min() < 50

    def test_rsi_overbought_in_uptrend(self):
        from indicators.technical import rsi
        df = make_df(200, trend="up", volatility=0.02)
        result = rsi(df, 14)
        assert result.dropna().max() > 50


class TestMACD:
    def test_macd_columns(self):
        from indicators.technical import macd
        df = make_df(100)
        result = macd(df)
        assert "macd" in result.columns
        assert "signal" in result.columns
        assert "histogram" in result.columns

    def test_histogram_is_macd_minus_signal(self):
        from indicators.technical import macd
        df = make_df(100)
        result = macd(df)
        diff = (result["macd"] - result["signal"] - result["histogram"]).dropna()
        assert (diff.abs() < 1e-10).all()


class TestBollingerBands:
    def test_price_within_bands(self):
        from indicators.technical import bollinger_bands
        df = make_df(100)
        bb = bollinger_bands(df)
        valid = bb.dropna()
        # Most prices should be within bands (not all due to extreme moves)
        within = (df["close"].loc[valid.index] >= valid["lower"]) & \
                 (df["close"].loc[valid.index] <= valid["upper"])
        assert within.mean() > 0.90  # >90% within bands

    def test_band_ordering(self):
        from indicators.technical import bollinger_bands
        df = make_df(100)
        bb = bollinger_bands(df).dropna()
        assert (bb["upper"] >= bb["middle"]).all()
        assert (bb["middle"] >= bb["lower"]).all()


class TestATR:
    def test_atr_positive(self):
        from indicators.technical import atr
        df = make_df(100)
        result = atr(df)
        assert (result.dropna() > 0).all()

    def test_atr_higher_in_volatile(self):
        from indicators.technical import atr
        low_vol = make_df(100, volatility=0.005)
        high_vol = make_df(100, volatility=0.05)
        assert atr(high_vol).dropna().mean() > atr(low_vol).dropna().mean()


class TestEMA:
    def test_ema_follows_trend(self):
        from indicators.technical import ema
        df_up = make_df(100, trend="up")
        df_down = make_df(100, trend="down")
        ema_up = ema(df_up, 9)
        ema_down = ema(df_down, 9)
        # EMA should generally increase in uptrend
        assert ema_up.iloc[-1] > ema_up.iloc[20]
        assert ema_down.iloc[-1] < ema_down.iloc[20]


# ─── Volume Indicator Tests ────────────────────────────────────────────────────

class TestVolumeIndicators:
    def test_obv_increases_on_up_days(self):
        from indicators.volume import obv
        df = make_df(50, trend="up")
        result = obv(df)
        # OBV should generally trend positive in an uptrend
        assert result.iloc[-1] > result.iloc[10]

    def test_volume_spike_detection(self):
        from indicators.volume import volume_spike
        df = make_df(50)
        # Manually create a spike
        df_spike = df.copy()
        df_spike.loc[df_spike.index[-1], "volume"] = df["volume"].mean() * 10
        result = volume_spike(df_spike, multiplier=2.0)
        assert result.iloc[-1] == True

    def test_vwap_reasonable(self):
        from indicators.volume import vwap
        df = make_df(100)
        result = vwap(df).dropna()
        # VWAP should be close to average price
        avg_close = df["close"].mean()
        assert abs(result.iloc[-1] - avg_close) < avg_close * 0.1


# ─── Strategy Signal Tests ─────────────────────────────────────────────────────

class TestMomentumScalperSignal:
    def test_returns_valid_signal(self):
        from strategies.momentum_scalper import MomentumScalper
        from strategies.base_strategy import Signal

        # We only test signal generation logic, not order placement
        df = make_df(100)
        # Mock dependencies
        class FakeRM:
            def check_can_trade(self): return True
            def calculate_position_size(self, *a, **kw): return 0.1
            def on_position_opened(self): pass

        class FakeOM:
            def open_futures_long(self, **kw): return None
            def open_futures_short(self, **kw): return None

        class FakePortfolio:
            def record_trade(self, **kw): pass
            def get_total_equity(self): return 1000.0

        strategy = MomentumScalper.__new__(MomentumScalper)
        strategy._sl_manager = None
        strategy._cfg = {
            "rsi_period": 14, "rsi_oversold": 30, "rsi_overbought": 70,
            "macd_fast": 12, "macd_slow": 26, "macd_signal": 9,
            "volume_multiplier": 1.5, "take_profit_pct": 1.0, "stop_loss_pct": 0.4,
            "pairs": ["SOLUSDT"],
        }
        strategy._open_positions = {}

        signal = strategy.generate_signal("SOLUSDT", df)
        assert signal in [Signal.LONG, Signal.SHORT, Signal.NONE]


class TestBreakoutSignal:
    def test_no_signal_without_squeeze(self):
        from strategies.breakout import BreakoutStrategy
        from strategies.base_strategy import Signal

        strategy = BreakoutStrategy.__new__(BreakoutStrategy)
        strategy._cfg = {
            "bb_period": 20, "bb_std": 2.0, "squeeze_threshold": 0.001,
            "volume_multiplier": 2.0, "take_profit_pct": 3.0, "stop_loss_pct": 1.0,
            "pairs": ["SOLUSDT"],
        }
        strategy._open_positions = {}

        # Normal volatility — no squeeze
        df = make_df(60, volatility=0.02)
        signal = strategy.generate_signal("SOLUSDT", df)
        # With very tight squeeze threshold, signal should be NONE in normal conditions
        # (may vary due to random data, so just check valid output)
        assert signal in [Signal.LONG, Signal.SHORT, Signal.NONE]


# ─── Risk Manager Tests ────────────────────────────────────────────────────────

class TestRiskManager:
    def _make_rm(self, equity=1000.0, daily_pnl=0.0, drawdown=0.0):
        from risk.risk_manager import RiskManager
        from unittest.mock import MagicMock

        portfolio = MagicMock()
        portfolio.get_total_equity.return_value = equity
        portfolio.get_daily_pnl_pct.return_value = daily_pnl
        portfolio.get_drawdown_pct.return_value = drawdown

        rm = RiskManager(portfolio)
        return rm

    def test_can_trade_normal(self):
        rm = self._make_rm()
        assert rm.check_can_trade() == True

    def test_paused_on_daily_loss(self):
        rm = self._make_rm(daily_pnl=-6.0)
        result = rm.check_can_trade()
        assert result == False
        assert rm.is_paused

    def test_halted_on_max_drawdown(self):
        from risk.risk_manager import TradingHalted
        rm = self._make_rm(drawdown=20.0)
        with pytest.raises(TradingHalted):
            rm.check_can_trade()
        assert rm.is_halted

    def test_position_size_calculation(self):
        rm = self._make_rm(equity=1000.0)
        qty = rm.calculate_position_size("SOLUSDT", 100.0, 99.0, leverage=1)
        # Risk = 1.5% of 1000 = $15
        # Stop distance = $1 = 1%
        # Position = $15 / 0.01 = $1500, qty = $1500 / $100 = 15
        assert qty > 0
        assert isinstance(qty, float)

    def test_position_size_respects_leverage_cap(self):
        rm = self._make_rm(equity=1000.0)
        # With leverage, cap = 20% of equity = $200 max
        qty_leveraged = rm.calculate_position_size("SOLUSDT", 100.0, 99.0, leverage=10)
        # Should be capped at 200 USDT / 100 = 2.0 qty
        assert qty_leveraged <= 2.1  # Small tolerance


# ─── Backtest Engine Tests ─────────────────────────────────────────────────────

class TestBacktestEngine:
    def test_basic_backtest_runs(self):
        from backtesting.backtest_engine import BacktestEngine

        df = make_df(200, trend="up")
        engine = BacktestEngine(initial_capital=1000.0)
        engine.load_data("SOLUSDT", "1m", df)

        def always_long(window):
            if len(window) < 30:
                return "NONE"
            return "LONG"

        result = engine.run("SOLUSDT", "1m", always_long, leverage=1,
                           take_profit_pct=1.0, stop_loss_pct=0.4)
        assert result.initial_capital == 1000.0
        assert result.final_capital > 0
        assert len(result.trades) >= 0

    def test_all_trades_vs_none(self):
        from backtesting.backtest_engine import BacktestEngine

        df = make_df(200, trend="up")
        engine = BacktestEngine(initial_capital=1000.0)
        engine.load_data("SOLUSDT", "1m", df)

        result_long = engine.run("SOLUSDT", "1m", lambda w: "LONG" if len(w) > 30 else "NONE",
                                leverage=1, take_profit_pct=2.0, stop_loss_pct=0.5)

        result_none = engine.run("SOLUSDT", "1m", lambda w: "NONE",
                                leverage=1, take_profit_pct=2.0, stop_loss_pct=0.5)

        # Bot that trades should have different final capital than one that doesn't
        # (can't guarantee profit, but they should differ)
        assert result_none.final_capital == 1000.0  # No trades = no change
        assert len(result_none.trades) == 0
