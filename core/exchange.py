"""
Binance API wrapper with WebSocket support, rate limit handling, and retry logic.
Supports both Spot and USD-M Futures.
"""

import asyncio
import time
import logging
from typing import Optional, Dict, List, Any
from binance.client import Client
from binance.exceptions import BinanceAPIException, BinanceRequestException
from binance import AsyncClient, BinanceSocketManager
import config

logger = logging.getLogger(__name__)


class ExchangeClient:
    """Thread-safe Binance client with automatic retry and rate limit handling."""

    def __init__(self):
        if config.BINANCE_TESTNET:
            api_key = config.BINANCE_TESTNET_API_KEY
            api_secret = config.BINANCE_TESTNET_SECRET_KEY
        else:
            api_key = config.BINANCE_API_KEY
            api_secret = config.BINANCE_SECRET_KEY

        self.client = Client(
            api_key,
            api_secret,
            testnet=config.BINANCE_TESTNET,
        )
        self._async_client: Optional[AsyncClient] = None
        self._bsm: Optional[BinanceSocketManager] = None
        self._request_weight_used = 0
        self._last_weight_reset = time.time()

    async def init_async(self):
        """Initialize async client and socket manager."""
        if config.BINANCE_TESTNET:
            self._async_client = await AsyncClient.create(
                config.BINANCE_TESTNET_API_KEY,
                config.BINANCE_TESTNET_SECRET_KEY,
                testnet=True,
            )
        else:
            self._async_client = await AsyncClient.create(
                config.BINANCE_API_KEY,
                config.BINANCE_SECRET_KEY,
            )
        self._bsm = BinanceSocketManager(self._async_client)
        logger.info("Async Binance client initialized (testnet=%s)", config.BINANCE_TESTNET)

    async def close(self):
        if self._async_client:
            await self._async_client.close_connection()

    # ─── Market Data ───────────────────────────────────────────────────────────

    def get_klines(self, symbol: str, interval: str, limit: int = 500) -> List[List]:
        """Fetch OHLCV candles with retry logic."""
        return self._retry(
            lambda: self.client.get_klines(symbol=symbol, interval=interval, limit=limit)
        )

    def get_futures_klines(self, symbol: str, interval: str, limit: int = 500) -> List[List]:
        """Fetch futures OHLCV candles."""
        return self._retry(
            lambda: self.client.futures_klines(symbol=symbol, interval=interval, limit=limit)
        )

    def get_orderbook(self, symbol: str, limit: int = 20) -> Dict:
        return self._retry(lambda: self.client.get_order_book(symbol=symbol, limit=limit))

    def get_ticker(self, symbol: str) -> Dict:
        return self._retry(lambda: self.client.get_symbol_ticker(symbol=symbol))

    def get_account_balance(self) -> List[Dict]:
        """Get spot account balances."""
        return self._retry(lambda: self.client.get_account())

    def get_futures_balance(self) -> List[Dict]:
        """Get futures account balances."""
        return self._retry(lambda: self.client.futures_account_balance())

    def get_futures_position(self, symbol: str) -> Optional[Dict]:
        """Get open futures position for a symbol."""
        positions = self._retry(lambda: self.client.futures_position_information(symbol=symbol))
        for p in positions:
            if float(p["positionAmt"]) != 0:
                return p
        return None

    def get_all_futures_positions(self) -> List[Dict]:
        """Get all open futures positions."""
        positions = self._retry(lambda: self.client.futures_position_information())
        return [p for p in positions if float(p["positionAmt"]) != 0]

    def get_funding_rate(self, symbol: str) -> float:
        """Get current funding rate for a perpetual futures symbol."""
        data = self._retry(lambda: self.client.futures_mark_price(symbol=symbol))
        return float(data.get("lastFundingRate", 0))

    def get_all_funding_rates(self) -> Dict[str, float]:
        """Get funding rates for all perpetual futures."""
        data = self._retry(lambda: self.client.futures_mark_price())
        return {item["symbol"]: float(item.get("lastFundingRate", 0)) for item in data}

    # ─── Orders ────────────────────────────────────────────────────────────────

    def set_leverage(self, symbol: str, leverage: int) -> Dict:
        """Set leverage for a futures symbol."""
        return self._retry(lambda: self.client.futures_change_leverage(
            symbol=symbol, leverage=leverage
        ))

    def set_margin_type(self, symbol: str, margin_type: str = "ISOLATED") -> Dict:
        """Set margin type (ISOLATED or CROSSED)."""
        try:
            return self._retry(lambda: self.client.futures_change_margin_type(
                symbol=symbol, marginType=margin_type
            ))
        except BinanceAPIException as e:
            if "No need to change margin type" in str(e):
                return {}
            raise

    def place_futures_order(
        self,
        symbol: str,
        side: str,
        order_type: str,
        quantity: float,
        price: Optional[float] = None,
        stop_price: Optional[float] = None,
        reduce_only: bool = False,
        time_in_force: str = "GTC",
    ) -> Dict:
        """Place a futures order (MARKET, LIMIT, STOP_MARKET, TAKE_PROFIT_MARKET)."""
        params: Dict[str, Any] = {
            "symbol": symbol,
            "side": side,
            "type": order_type,
            "quantity": quantity,
            "reduceOnly": reduce_only,
        }
        if price:
            params["price"] = price
            params["timeInForce"] = time_in_force
        if stop_price:
            params["stopPrice"] = stop_price

        return self._retry(lambda: self.client.futures_create_order(**params))

    def place_spot_order(
        self,
        symbol: str,
        side: str,
        order_type: str,
        quantity: float,
        price: Optional[float] = None,
        time_in_force: str = "GTC",
    ) -> Dict:
        """Place a spot order."""
        params: Dict[str, Any] = {
            "symbol": symbol,
            "side": side,
            "type": order_type,
            "quantity": quantity,
        }
        if price:
            params["price"] = price
            params["timeInForce"] = time_in_force

        return self._retry(lambda: self.client.create_order(**params))

    def cancel_futures_order(self, symbol: str, order_id: int) -> Dict:
        return self._retry(lambda: self.client.futures_cancel_order(
            symbol=symbol, orderId=order_id
        ))

    def cancel_all_futures_orders(self, symbol: str) -> Dict:
        return self._retry(lambda: self.client.futures_cancel_all_open_orders(symbol=symbol))

    def get_open_futures_orders(self, symbol: str) -> List[Dict]:
        return self._retry(lambda: self.client.futures_get_open_orders(symbol=symbol))

    # ─── WebSocket Streams ─────────────────────────────────────────────────────

    def get_kline_socket(self, symbol: str, interval: str):
        """Return a WebSocket context manager for live kline data."""
        if not self._bsm:
            raise RuntimeError("Call init_async() first")
        return self._bsm.kline_futures_socket(symbol.lower(), interval)

    def get_symbol_ticker_socket(self, symbol: str):
        """Return a WebSocket context manager for best bid/ask."""
        if not self._bsm:
            raise RuntimeError("Call init_async() first")
        return self._bsm.symbol_miniticker_socket(symbol.lower())

    # ─── Retry Logic ───────────────────────────────────────────────────────────

    def _retry(self, fn, max_attempts: int = 4):
        """Execute fn with exponential backoff on rate limit / network errors."""
        delay = 2
        for attempt in range(max_attempts):
            try:
                return fn()
            except BinanceAPIException as e:
                if e.status_code == 429:
                    logger.warning("Rate limit hit (429). Waiting %ss...", delay)
                    time.sleep(delay)
                    delay *= 2
                elif e.status_code == 418:
                    logger.error("IP banned (418). Waiting %ss...", delay * 4)
                    time.sleep(delay * 4)
                    delay *= 2
                else:
                    raise
            except BinanceRequestException as e:
                logger.warning("Network error: %s. Retry %d/%d", e, attempt + 1, max_attempts)
                time.sleep(delay)
                delay *= 2
            except Exception as e:
                if attempt == max_attempts - 1:
                    raise
                logger.warning("Unexpected error: %s. Retry %d/%d", e, attempt + 1, max_attempts)
                time.sleep(delay)
                delay *= 2
        raise RuntimeError(f"All {max_attempts} attempts failed")
