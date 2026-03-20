"""
Telegram alerts for trade execution, daily PnL, drawdown breaches, and errors.
"""

import asyncio
import logging
import aiohttp
from typing import Optional
import config

logger = logging.getLogger(__name__)

TELEGRAM_API_URL = "https://api.telegram.org/bot{token}/sendMessage"


class TelegramAlerter:
    """Sends alerts via Telegram bot."""

    def __init__(self):
        self._token = config.TELEGRAM_BOT_TOKEN
        self._chat_id = config.TELEGRAM_CHAT_ID
        self._enabled = bool(self._token and self._chat_id)
        if not self._enabled:
            logger.warning("Telegram alerts disabled (token/chat_id not configured)")

    async def send(self, message: str, parse_mode: str = "Markdown"):
        if not self._enabled:
            return
        url = TELEGRAM_API_URL.format(token=self._token)
        payload = {
            "chat_id": self._chat_id,
            "text": message,
            "parse_mode": parse_mode,
        }
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if resp.status != 200:
                        logger.warning("Telegram send failed: HTTP %d", resp.status)
        except Exception as e:
            logger.warning("Telegram alert error: %s", e)

    async def trade_opened(self, strategy: str, symbol: str, side: str, price: float, quantity: float, leverage: int):
        emoji = "🟢" if side == "BUY" else "🔴"
        msg = (
            f"{emoji} *Trade Opened*\n"
            f"Strategy: `{strategy}`\n"
            f"Symbol: `{symbol}`\n"
            f"Side: `{side}` | Leverage: `{leverage}x`\n"
            f"Price: `{price:.4f}` | Qty: `{quantity:.4f}`"
        )
        await self.send(msg)

    async def trade_closed(self, strategy: str, symbol: str, pnl_usdt: float, pnl_pct: float):
        emoji = "✅" if pnl_usdt > 0 else "❌"
        msg = (
            f"{emoji} *Trade Closed*\n"
            f"Strategy: `{strategy}`\n"
            f"Symbol: `{symbol}`\n"
            f"PnL: `{pnl_usdt:+.2f} USDT` (`{pnl_pct:+.2f}%`)"
        )
        await self.send(msg)

    async def daily_summary(self, daily_pnl_pct: float, monthly_pnl_pct: float, equity: float, drawdown_pct: float):
        emoji = "📈" if daily_pnl_pct >= 0 else "📉"
        msg = (
            f"{emoji} *Daily Summary*\n"
            f"Daily PnL: `{daily_pnl_pct:+.2f}%`\n"
            f"Monthly PnL: `{monthly_pnl_pct:+.2f}%`\n"
            f"Equity: `${equity:,.2f} USDT`\n"
            f"Drawdown: `{drawdown_pct:.1f}%`"
        )
        await self.send(msg)

    async def risk_alert(self, alert_type: str, details: str):
        msg = f"⚠️ *Risk Alert: {alert_type}*\n{details}"
        await self.send(msg)

    async def error_alert(self, error: str):
        msg = f"🚨 *Bot Error*\n`{error[:500]}`"
        await self.send(msg)

    async def bot_started(self, testnet: bool):
        mode = "TESTNET" if testnet else "LIVE"
        msg = f"🤖 *Trading Bot Started*\nMode: `{mode}`\nStrategies: All enabled"
        await self.send(msg)
