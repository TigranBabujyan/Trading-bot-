"""
ML Model Trainer — trains and saves models for each trading pair.
Retrains every 30 days using walk-forward approach.

Usage:
    python -m ml.trainer --symbol SOLUSDT --interval 1m
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.exchange import ExchangeClient
from ml.model import HybridMLFilter
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def train_model(symbol: str, interval: str = "1m", candles: int = 5000):
    """Fetch historical data and train ML model for a symbol."""
    logger.info("Fetching %d candles for %s %s...", candles, symbol, interval)
    exchange = ExchangeClient()
    raw = exchange.get_futures_klines(symbol, interval, limit=candles)

    df = pd.DataFrame(raw, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
    ])
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df.set_index("open_time", inplace=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)

    logger.info("Training model for %s...", symbol)
    model = HybridMLFilter()
    success = model.train(df)

    if success:
        model.save(symbol)
        logger.info("Model saved for %s", symbol)
    else:
        logger.error("Training failed for %s", symbol)

    return success


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="SOLUSDT")
    parser.add_argument("--interval", default="1m")
    parser.add_argument("--candles", type=int, default=5000)
    args = parser.parse_args()
    train_model(args.symbol, args.interval, args.candles)
