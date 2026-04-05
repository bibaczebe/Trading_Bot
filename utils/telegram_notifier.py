"""
Telegram Notifier — sends alerts and reports via Telegram Bot API.
"""
import asyncio
import logging
from typing import Optional
from telegram import Bot
from telegram.error import TelegramError
from tenacity import retry, stop_after_attempt, wait_fixed

logger = logging.getLogger(__name__)


class TelegramNotifier:
    def __init__(self, token: str, chat_id: str, enabled: bool = True):
        self.token = token
        self.chat_id = chat_id
        self.enabled = enabled
        self._bot: Optional[Bot] = None

    @property
    def bot(self) -> Bot:
        if not self._bot:
            self._bot = Bot(token=self.token)
        return self._bot

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(2))
    async def send(self, message: str, parse_mode: str = "HTML") -> bool:
        if not self.enabled:
            return True
        if not self.token or self.token.startswith("REPLACE"):
            logger.warning("Telegram token not configured.")
            return False
        try:
            await self.bot.send_message(
                chat_id=self.chat_id,
                text=message,
                parse_mode=parse_mode,
            )
            return True
        except TelegramError as e:
            logger.error(f"Telegram send error: {e}")
            return False

    async def send_signal_alert(self, signal: dict) -> bool:
        symbol = signal.get("symbol", "?")
        direction = signal.get("direction", "?")
        confidence = signal.get("confidence", 0)
        entry = signal.get("entry_price", 0)
        sl = signal.get("stop_loss", 0)
        tp = signal.get("take_profit", 0)
        rr = signal.get("risk_reward", 0)

        emoji = "🟢" if direction == "LONG" else "🔴"
        msg = (
            f"{emoji} <b>NEW SIGNAL — {symbol}</b>\n"
            f"Direction: <b>{direction}</b>\n"
            f"Confidence: <b>{confidence:.1f}%</b>\n"
            f"Entry: <code>{entry:.4f}</code>\n"
            f"Stop Loss: <code>{sl:.4f}</code>\n"
            f"Take Profit: <code>{tp:.4f}</code>\n"
            f"R:R Ratio: <b>{rr:.2f}</b>"
        )
        return await self.send(msg)

    async def send_trade_opened(self, trade: dict) -> bool:
        symbol = trade.get("symbol", "?")
        direction = trade.get("direction", "?")
        size = trade.get("position_size_usdt", 0)
        leverage = trade.get("leverage", 1)
        entry = trade.get("execution_price", 0)

        emoji = "📈" if direction == "LONG" else "📉"
        msg = (
            f"{emoji} <b>TRADE OPENED — {symbol}</b>\n"
            f"Direction: <b>{direction}</b>\n"
            f"Size: <b>${size:.2f}</b> @ x{leverage}\n"
            f"Entry Price: <code>{entry:.4f}</code>\n"
            f"Order ID: <code>{trade.get('order_id', 'N/A')}</code>"
        )
        return await self.send(msg)

    async def send_trade_closed(self, trade: dict) -> bool:
        symbol = trade.get("symbol", "?")
        pnl = trade.get("pnl_usdt", 0)
        pnl_pct = trade.get("pnl_percent", 0)
        reason = trade.get("close_reason", "N/A")

        emoji = "✅" if pnl >= 0 else "❌"
        sign = "+" if pnl >= 0 else ""
        msg = (
            f"{emoji} <b>TRADE CLOSED — {symbol}</b>\n"
            f"P&L: <b>{sign}{pnl:.2f} USDT ({sign}{pnl_pct:.2f}%)</b>\n"
            f"Reason: {reason}\n"
            f"Duration: {trade.get('duration', 'N/A')}"
        )
        return await self.send(msg)

    async def send_risk_blocked(self, reason: str, symbol: str) -> bool:
        msg = (
            f"⛔ <b>TRADE BLOCKED — {symbol}</b>\n"
            f"Reason: {reason}"
        )
        return await self.send(msg)

    async def send_error(self, agent: str, error: str) -> bool:
        msg = (
            f"🚨 <b>ERROR in {agent}</b>\n"
            f"<code>{error[:500]}</code>"
        )
        return await self.send(msg)

    async def send_daily_summary(self, stats: dict) -> bool:
        pnl = stats.get("daily_pnl", 0)
        sign = "+" if pnl >= 0 else ""
        msg = (
            f"📊 <b>DAILY SUMMARY</b>\n"
            f"Trades Today: {stats.get('trades_today', 0)}\n"
            f"Win Rate: {stats.get('win_rate', 0):.1f}%\n"
            f"Daily P&L: <b>{sign}{pnl:.2f} USDT</b>\n"
            f"Balance: {stats.get('balance', 0):.2f} USDT\n"
            f"Open Positions: {stats.get('open_positions', 0)}"
        )
        return await self.send(msg)

    async def send_weekly_report(self, report_html: str) -> bool:
        """Send a summary of the weekly HTML report via Telegram."""
        msg = (
            f"📈 <b>WEEKLY PERFORMANCE REPORT</b>\n"
            f"{report_html[:3500]}"
        )
        return await self.send(msg)

    async def send_text(self, text: str) -> bool:
        return await self.send(text)
