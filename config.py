"""
Central configuration for the Binance Trading Bot.
All strategy parameters, risk limits, and pair lists are defined here.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ─── Exchange ──────────────────────────────────────────────────────────────────
BINANCE_API_KEY = os.getenv("BINANCE_API_KEY", "")
BINANCE_SECRET_KEY = os.getenv("BINANCE_SECRET_KEY", "")
BINANCE_TESTNET = os.getenv("BINANCE_TESTNET", "false").lower() == "true"
BINANCE_TESTNET_API_KEY = os.getenv("BINANCE_TESTNET_API_KEY", "")
BINANCE_TESTNET_SECRET_KEY = os.getenv("BINANCE_TESTNET_SECRET_KEY", "")

# ─── Trading Pairs ─────────────────────────────────────────────────────────────
# High-volatility pairs for aggressive strategies
FUTURES_PAIRS = [
    "SOLUSDT",
    "BNBUSDT",
    "ETHUSDT",
    "BTCUSDT",
    "AVAXUSDT",
    "DOTUSDT",
]

SPOT_PAIRS = [
    "SOLUSDT",
    "BNBUSDT",
    "ETHUSDT",
    "BTCUSDT",
]

# Grid bot pairs (best for sideways markets)
GRID_PAIRS = [
    "ETHUSDT",
    "BNBUSDT",
]

# ─── Leverage Settings ─────────────────────────────────────────────────────────
LEVERAGE_CONFIG = {
    "momentum_scalper": 15,   # 10–20x aggressive scalping
    "breakout": 8,            # 5–10x breakout
    "trend_follower": 7,      # 5–10x trend following
    "grid_bot": 2,            # Low leverage for grid
    "funding_rate_arb": 1,    # Delta-neutral, no directional leverage
    "power_law": 5,           # Moderate leverage — outlier hunting
}

# ─── Risk Management ───────────────────────────────────────────────────────────
RISK_CONFIG = {
    "max_risk_per_trade_pct": 1.5,     # Max 1.5% account per trade
    "max_concurrent_positions": 8,     # Max open positions at once
    "daily_loss_limit_pct": 5.0,       # Pause trading if daily loss > 5%
    "max_drawdown_pct": 15.0,          # Stop all trading if drawdown > 15%
    "capital_on_leverage_pct": 20.0,   # Max 20% of capital in leveraged positions
    "liquidation_buffer_pct": 10.0,    # Never approach within 10% of liquidation
}

# Override from env if set
if os.getenv("MAX_DAILY_LOSS_PCT"):
    RISK_CONFIG["daily_loss_limit_pct"] = float(os.getenv("MAX_DAILY_LOSS_PCT"))
if os.getenv("MAX_DRAWDOWN_PCT"):
    RISK_CONFIG["max_drawdown_pct"] = float(os.getenv("MAX_DRAWDOWN_PCT"))

# ─── Strategy Parameters ───────────────────────────────────────────────────────
MOMENTUM_SCALPER_CONFIG = {
    "timeframe": "1m",
    "rsi_period": 14,
    "rsi_oversold": 30,
    "rsi_overbought": 70,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "volume_multiplier": 1.5,    # Signal requires volume 1.5x average
    "take_profit_pct": 1.0,
    "stop_loss_pct": 0.4,
    "pairs": ["SOLUSDT", "BNBUSDT", "ETHUSDT"],
}

BREAKOUT_CONFIG = {
    "timeframe": "15m",
    "bb_period": 20,
    "bb_std": 2.0,
    "squeeze_threshold": 0.02,   # BB width / price < 2% = squeeze
    "volume_multiplier": 2.0,    # Breakout needs 2x average volume
    "take_profit_pct": 3.0,
    "stop_loss_pct": 1.0,
    "pairs": ["SOLUSDT", "BTCUSDT", "ETHUSDT"],
}

GRID_BOT_CONFIG = {
    "grid_levels": 10,
    "grid_spacing_pct": 0.8,     # 0.8% between each grid level
    "total_investment_pct": 30,  # Use 30% of available balance per pair
    "atr_period": 14,
    "atr_multiplier": 3.0,       # Grid range = ATR * multiplier
    "pairs": GRID_PAIRS,
}

TREND_FOLLOWER_CONFIG = {
    "timeframe": "1h",
    "ema_fast": 9,
    "ema_slow": 21,
    "ema_trend_filter": 200,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "take_profit_pct": 5.0,
    "stop_loss_pct": 1.5,
    "trailing_stop_pct": 1.0,
    "pairs": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
}

FUNDING_RATE_ARB_CONFIG = {
    "min_funding_rate": 0.001,   # 0.1% — enter arb above this threshold
    "check_interval_seconds": 300,
    "pairs": FUTURES_PAIRS,
}

# ─── Power Law Strategy Toggle ────────────────────────────────────────────────
# When True: bot operates in "Outlier Hunter" mode
#   - Wide-net entries, no take-profit, dynamic trailing stop
#   - Low win rate (~10-20%) but catches massive outlier moves
#   - Tiny fixed risk per trade (0.5% equity) to "stay in the game"
# When False: Normal Distribution mode (existing rule-based strategies)
#   - Higher win rate (50-70%), fixed TP/SL, consistent returns
USE_POWER_LAW_STRATEGY = False

# ─── Enabled Strategies ────────────────────────────────────────────────────────
ENABLED_STRATEGIES = {
    "momentum_scalper": True,
    "breakout": True,
    "grid_bot": True,
    "trend_follower": True,
    "funding_rate_arb": True,
    "power_law": False,   # Enabled automatically when USE_POWER_LAW_STRATEGY=True
}

# ─── On-Chain API Keys (optional) ─────────────────────────────────────────────
CRYPTOQUANT_API_KEY = os.getenv("CRYPTOQUANT_API_KEY", "")
GLASSNODE_API_KEY = os.getenv("GLASSNODE_API_KEY", "")

# ─── Monitoring ────────────────────────────────────────────────────────────────
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = "logs/trading_bot.log"
DASHBOARD_REFRESH_SECONDS = 5
