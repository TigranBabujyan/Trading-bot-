"""
Main orchestrator — starts all strategies concurrently and manages the bot lifecycle.

Usage:
    python main.py                  # Live trading
    python main.py --testnet        # Testnet/paper trading
    python main.py --backtest       # Run backtests only

Features:
- Market regime detection (trending vs ranging) — activates appropriate strategies
- All strategies run concurrently via asyncio
- Risk manager gates all trade signals
- Daily summary alerts via Telegram
- Emergency kill-switch on SIGINT/SIGTERM
"""

import asyncio
import argparse
import logging
import signal
import sys
from datetime import datetime, time as dtime

import config
from monitoring.logger import setup_logging
from core.exchange import ExchangeClient
from core.data_feed import DataFeed
from core.order_manager import OrderManager
from core.portfolio import Portfolio
from risk.risk_manager import RiskManager
from strategies.momentum_scalper import MomentumScalper
from strategies.breakout import BreakoutStrategy
from strategies.trend_follower import TrendFollower
from strategies.funding_rate_arb import FundingRateArb
from strategies.grid_bot import GridBot
from monitoring.alerts import TelegramAlerter
from monitoring.dashboard import Dashboard

logger = logging.getLogger(__name__)


class TradingBot:
    def __init__(self, testnet: bool = False):
        self._running = False
        self._testnet = testnet or config.BINANCE_TESTNET

        setup_logging(config.LOG_LEVEL, config.LOG_FILE)

        # Core components
        self.exchange = ExchangeClient()
        self.portfolio = Portfolio(self.exchange)
        self.risk_manager = RiskManager(self.portfolio)
        self.order_manager = OrderManager(self.exchange)
        self.data_feed = DataFeed(self.exchange)
        self.alerter = TelegramAlerter()

        # Strategies
        self.strategies = []
        self._grid_bots = {}

        # Dashboard
        self.dashboard = Dashboard(self.portfolio, self.exchange)

    async def start(self):
        """Initialize and start the bot."""
        logger.info("=" * 60)
        logger.info("Binance Trading Bot starting (testnet=%s)", self._testnet)
        logger.info("=" * 60)

        await self.alerter.bot_started(self._testnet)
        await self.exchange.init_async()

        self._setup_strategies()
        self._subscribe_data_feeds()

        self._running = True

        # Start all concurrent tasks
        tasks = [
            asyncio.create_task(self.data_feed.start_websockets(), name="data_feed"),
            asyncio.create_task(self._daily_summary_loop(), name="daily_summary"),
            asyncio.create_task(self._risk_monitor_loop(), name="risk_monitor"),
            asyncio.create_task(self.dashboard.run(), name="dashboard"),
        ]

        # Funding rate arb runs its own loop
        if config.ENABLED_STRATEGIES.get("funding_rate_arb"):
            funding_arb = FundingRateArb(
                self.exchange, self.order_manager, self.portfolio, self.risk_manager
            )
            tasks.append(asyncio.create_task(funding_arb.run(), name="funding_rate_arb"))

        logger.info("Bot running with %d strategies", len(self.strategies))

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            logger.info("Bot tasks cancelled")

    def _setup_strategies(self):
        """Instantiate enabled strategies."""
        cfg = config.ENABLED_STRATEGIES

        if cfg.get("momentum_scalper"):
            self.strategies.append(MomentumScalper(
                self.order_manager, self.risk_manager, self.portfolio
            ))
        if cfg.get("breakout"):
            self.strategies.append(BreakoutStrategy(
                self.order_manager, self.risk_manager, self.portfolio
            ))
        if cfg.get("trend_follower"):
            self.strategies.append(TrendFollower(
                self.order_manager, self.risk_manager, self.portfolio
            ))

        # Grid bots (one per pair)
        if cfg.get("grid_bot"):
            for symbol in config.GRID_PAIRS:
                self._grid_bots[symbol] = GridBot(
                    symbol, self.exchange, self.portfolio, self.risk_manager
                )

        logger.info("Strategies loaded: %s", [s.name for s in self.strategies])

    def _subscribe_data_feeds(self):
        """Subscribe strategies to appropriate data feeds."""
        # 1m feed for momentum scalper
        for symbol in config.MOMENTUM_SCALPER_CONFIG["pairs"]:
            async def scalper_callback(sym, interval, df, _sym=symbol):
                for s in self.strategies:
                    if s.name == "momentum_scalper":
                        await s.on_candle(sym, interval, df)
            self.data_feed.subscribe(symbol, "1m", scalper_callback, is_futures=True)

        # 15m feed for breakout
        for symbol in config.BREAKOUT_CONFIG["pairs"]:
            async def breakout_callback(sym, interval, df, _sym=symbol):
                for s in self.strategies:
                    if s.name == "breakout":
                        await s.on_candle(sym, interval, df)
            self.data_feed.subscribe(symbol, "15m", breakout_callback, is_futures=True)

        # 1h feed for trend follower
        for symbol in config.TREND_FOLLOWER_CONFIG["pairs"]:
            async def trend_callback(sym, interval, df, _sym=symbol):
                for s in self.strategies:
                    if s.name == "trend_follower":
                        await s.on_candle(sym, interval, df)
            self.data_feed.subscribe(symbol, "1h", trend_callback, is_futures=True)

        # 1h feed for grid bot setup
        for symbol in config.GRID_PAIRS:
            async def grid_callback(sym, interval, df, _sym=symbol):
                bot = self._grid_bots.get(sym)
                if bot and not bot.is_active:
                    bot.setup_grid(df)
            self.data_feed.subscribe(symbol, "1h", grid_callback, is_futures=False)

    async def _daily_summary_loop(self):
        """Send daily summary at midnight UTC."""
        while self._running:
            now = datetime.utcnow()
            # Sleep until next midnight
            seconds_until_midnight = (
                (24 - now.hour - 1) * 3600 +
                (60 - now.minute - 1) * 60 +
                (60 - now.second)
            )
            await asyncio.sleep(seconds_until_midnight)
            self.risk_manager.reset_daily_pause()
            stats = self.portfolio.get_stats()
            await self.alerter.daily_summary(
                daily_pnl_pct=stats.get("daily_pnl_pct", 0),
                monthly_pnl_pct=stats.get("monthly_pnl_pct", 0),
                equity=stats.get("current_equity", 0),
                drawdown_pct=stats.get("drawdown_pct", 0),
            )

    async def _risk_monitor_loop(self):
        """Continuously monitor risk limits and halt if breached."""
        while self._running:
            try:
                drawdown = self.portfolio.get_drawdown_pct()
                if drawdown >= config.RISK_CONFIG["max_drawdown_pct"]:
                    logger.critical("MAX DRAWDOWN REACHED (%.1f%%). Closing all positions!", drawdown)
                    await self.alerter.risk_alert(
                        "MAX DRAWDOWN",
                        f"Drawdown: {drawdown:.1f}% — closing all positions"
                    )
                    self.order_manager.close_all_positions()
            except Exception as e:
                logger.error("Risk monitor error: %s", e)
            await asyncio.sleep(30)

    async def stop(self):
        """Graceful shutdown."""
        logger.warning("Shutting down bot...")
        self._running = False
        self.order_manager.close_all_positions()
        await self.exchange.close()
        logger.info("Bot stopped cleanly.")


async def run_backtests():
    """Run backtests on all strategies using historical data."""
    from backtesting.backtest_engine import BacktestEngine
    from strategies.momentum_scalper import MomentumScalper
    from indicators.technical import rsi, macd
    from indicators.volume import volume_spike
    import pandas as pd

    logger.info("Running backtests...")
    exchange = ExchangeClient()

    engine = BacktestEngine(initial_capital=1000.0, commission_pct=0.04)

    for symbol in ["SOLUSDT", "ETHUSDT", "BNBUSDT"]:
        logger.info("Fetching historical data for %s...", symbol)
        raw = exchange.get_futures_klines(symbol, "1m", limit=1000)

        df = pd.DataFrame(raw, columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"
        ])
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
        df.set_index("open_time", inplace=True)
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)

        engine.load_data(symbol, "1m", df)

        cfg = config.MOMENTUM_SCALPER_CONFIG

        def signal_fn(window):
            from indicators.technical import rsi as calc_rsi, macd as calc_macd
            from indicators.volume import volume_spike as calc_vol_spike
            if len(window) < 30:
                return "NONE"
            rsi_s = calc_rsi(window, cfg["rsi_period"])
            macd_df = calc_macd(window, cfg["macd_fast"], cfg["macd_slow"], cfg["macd_signal"])
            vol = calc_vol_spike(window, multiplier=cfg["volume_multiplier"])
            last_rsi = rsi_s.iloc[-1]
            prev_hist = macd_df["histogram"].iloc[-2]
            curr_hist = macd_df["histogram"].iloc[-1]
            has_vol = vol.iloc[-1]
            if last_rsi < cfg["rsi_oversold"] and prev_hist < 0 and curr_hist > 0 and has_vol:
                return "LONG"
            if last_rsi > cfg["rsi_overbought"] and prev_hist > 0 and curr_hist < 0 and has_vol:
                return "SHORT"
            return "NONE"

        result = engine.run(
            symbol=symbol,
            interval="1m",
            signal_fn=signal_fn,
            leverage=config.LEVERAGE_CONFIG["momentum_scalper"],
            take_profit_pct=cfg["take_profit_pct"],
            stop_loss_pct=cfg["stop_loss_pct"],
        )
        result.print_summary()


def main():
    parser = argparse.ArgumentParser(description="Binance Trading Bot")
    parser.add_argument("--testnet", action="store_true", help="Use Binance testnet")
    parser.add_argument("--backtest", action="store_true", help="Run backtests only")
    args = parser.parse_args()

    setup_logging(config.LOG_LEVEL, config.LOG_FILE)

    if args.backtest:
        asyncio.run(run_backtests())
        return

    bot = TradingBot(testnet=args.testnet)

    def handle_signal(sig, frame):
        logger.warning("Received signal %s — shutting down...", sig)
        asyncio.create_task(bot.stop())
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    asyncio.run(bot.start())


if __name__ == "__main__":
    main()
