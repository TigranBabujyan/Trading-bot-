"""
Real-time data feed using WebSocket streams and OHLCV candle management.
Maintains an in-memory candle buffer for each symbol/interval pair.
"""

import asyncio
import logging
import pandas as pd
from typing import Dict, Callable, Optional
from core.exchange import ExchangeClient

logger = logging.getLogger(__name__)

# Kline field indices in Binance response
K_OPEN_TIME = 0
K_OPEN = 1
K_HIGH = 2
K_LOW = 3
K_CLOSE = 4
K_VOLUME = 5
K_CLOSE_TIME = 6


class CandleBuffer:
    """Rolling buffer of OHLCV candles for one symbol/interval."""

    def __init__(self, symbol: str, interval: str, max_candles: int = 500):
        self.symbol = symbol
        self.interval = interval
        self.max_candles = max_candles
        self._df: Optional[pd.DataFrame] = None

    def load_historical(self, raw_klines: list):
        """Initialize from REST API historical klines."""
        self._df = self._klines_to_df(raw_klines)
        logger.debug("Loaded %d candles for %s %s", len(self._df), self.symbol, self.interval)

    def update(self, kline: dict):
        """Update with a single kline event from WebSocket."""
        k = kline["k"]
        row = {
            "open_time": pd.to_datetime(k["t"], unit="ms"),
            "open": float(k["o"]),
            "high": float(k["h"]),
            "low": float(k["l"]),
            "close": float(k["c"]),
            "volume": float(k["v"]),
            "close_time": pd.to_datetime(k["T"], unit="ms"),
            "is_closed": k["x"],
        }
        new_row = pd.DataFrame([row]).set_index("open_time")

        if self._df is None:
            self._df = new_row
            return

        if row["open_time"] in self._df.index:
            # Update last candle (still open)
            self._df.loc[row["open_time"]] = new_row.iloc[0]
        else:
            # Append new closed candle
            self._df = pd.concat([self._df, new_row])
            if len(self._df) > self.max_candles:
                self._df = self._df.iloc[-self.max_candles:]

    @property
    def df(self) -> Optional[pd.DataFrame]:
        return self._df

    def _klines_to_df(self, klines: list) -> pd.DataFrame:
        df = pd.DataFrame(klines, columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", "taker_buy_base",
            "taker_buy_quote", "ignore",
        ])
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
        df.set_index("open_time", inplace=True)
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)
        df["is_closed"] = True
        return df[["open", "high", "low", "close", "volume", "is_closed"]]


class DataFeed:
    """
    Manages real-time candle data for multiple symbol/interval pairs.
    Uses REST for historical data and WebSocket for live updates.
    """

    def __init__(self, exchange: ExchangeClient):
        self.exchange = exchange
        self._buffers: Dict[str, CandleBuffer] = {}
        self._callbacks: Dict[str, list] = {}
        self._tasks: list = []

    def _key(self, symbol: str, interval: str) -> str:
        return f"{symbol}_{interval}"

    def subscribe(self, symbol: str, interval: str, callback: Callable, is_futures: bool = True):
        """Subscribe to live candle updates for a symbol/interval."""
        key = self._key(symbol, interval)
        if key not in self._buffers:
            self._buffers[key] = CandleBuffer(symbol, interval)
            self._callbacks[key] = []
            # Load historical data immediately
            try:
                if is_futures:
                    raw = self.exchange.get_futures_klines(symbol, interval, limit=200)
                else:
                    raw = self.exchange.get_klines(symbol, interval, limit=200)
                self._buffers[key].load_historical(raw)
            except Exception as e:
                logger.error("Failed to load historical klines for %s %s: %s", symbol, interval, e)
        self._callbacks[key].append(callback)
        logger.info("Subscribed to %s %s", symbol, interval)

    def get_candles(self, symbol: str, interval: str) -> Optional[pd.DataFrame]:
        """Get the current candle buffer as a DataFrame."""
        key = self._key(symbol, interval)
        buf = self._buffers.get(key)
        return buf.df if buf else None

    async def start_websockets(self):
        """Start all WebSocket streams for subscribed symbols."""
        for key, buf in self._buffers.items():
            task = asyncio.create_task(
                self._stream_klines(buf.symbol, buf.interval, key)
            )
            self._tasks.append(task)
        logger.info("Started %d WebSocket streams", len(self._tasks))

    async def _stream_klines(self, symbol: str, interval: str, key: str):
        """Stream kline data via WebSocket with auto-reconnect."""
        while True:
            try:
                socket = self.exchange.get_kline_socket(symbol, interval)
                async with socket as stream:
                    logger.info("WebSocket connected: %s %s", symbol, interval)
                    async for msg in stream:
                        if msg.get("e") == "kline":
                            self._buffers[key].update(msg)
                            if msg["k"]["x"]:  # Only fire callback on closed candle
                                for cb in self._callbacks.get(key, []):
                                    try:
                                        await cb(symbol, interval, self._buffers[key].df)
                                    except Exception as e:
                                        logger.error("Callback error for %s: %s", key, e)
            except Exception as e:
                logger.warning("WebSocket error for %s %s: %s. Reconnecting in 5s...", symbol, interval, e)
                await asyncio.sleep(5)

    async def stop(self):
        for task in self._tasks:
            task.cancel()
        self._tasks.clear()
