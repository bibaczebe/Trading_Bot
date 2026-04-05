"""
AGENT 5 — EXECUTION AGENT
Opens/closes positions on Binance Futures.
Manages SL, TP, trailing stop, breakeven, partial closes.
"""
import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from agents.risk_agent import ApprovedTrade, RiskAgent
from utils.binance_client import BinanceClient
from utils.telegram_notifier import TelegramNotifier

logger = logging.getLogger(__name__)


@dataclass
class OpenPosition:
    trade: ApprovedTrade
    order_id: str
    execution_price: float
    sl_order_id: Optional[str] = None
    tp_order_id: Optional[str] = None
    tp2_order_id: Optional[str] = None
    opened_at: float = field(default_factory=time.time)
    highest_price: float = 0.0    # For trailing stop (LONG)
    lowest_price: float = 9e9     # For trailing stop (SHORT)
    moved_to_breakeven: bool = False
    partial_closed: bool = False
    status: str = "open"          # open | partial | closed

    @property
    def symbol(self) -> str:
        return self.trade.proposal.symbol

    @property
    def direction(self) -> str:
        return self.trade.proposal.direction

    @property
    def age_hours(self) -> float:
        return (time.time() - self.opened_at) / 3600


@dataclass
class ClosedTrade:
    symbol: str
    direction: str
    entry_price: float
    exit_price: float
    position_size_usdt: float
    pnl_usdt: float
    pnl_percent: float
    close_reason: str
    duration: str
    opened_at: float
    closed_at: float
    order_id: str


class ExecutionAgent:
    def __init__(
        self,
        config: dict,
        binance: BinanceClient,
        telegram: TelegramNotifier,
        risk_agent: RiskAgent,
        input_queue: asyncio.Queue,
        closed_trades_queue: asyncio.Queue,
    ):
        self.config = config
        self.binance = binance
        self.telegram = telegram
        self.risk_agent = risk_agent
        self.input_queue = input_queue
        self.closed_trades_queue = closed_trades_queue
        self.exec_cfg = config.get("execution", {})
        self.running = False
        self.status = "idle"
        self._open_positions: dict[str, OpenPosition] = {}   # symbol -> OpenPosition
        self.total_pnl: float = 0.0
        self.trades_opened: int = 0
        self.trades_closed: int = 0

    async def run(self):
        self.running = True
        self.status = "running"
        logger.info("ExecutionAgent started.")
        asyncio.create_task(self._position_monitor())
        while self.running:
            try:
                trade: ApprovedTrade = await asyncio.wait_for(
                    self.input_queue.get(), timeout=5.0
                )
                self.status = "executing"
                await self._open_trade(trade)
                self.status = "monitoring"
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"ExecutionAgent error: {e}", exc_info=True)
                self.status = "error"
                await asyncio.sleep(2)

    async def stop(self):
        self.running = False
        self.status = "stopped"

    async def _open_trade(self, trade: ApprovedTrade):
        symbol = trade.proposal.symbol
        direction = trade.proposal.direction
        quantity = trade.position_size_coins
        leverage = trade.leverage

        if symbol in self._open_positions:
            logger.warning(f"ExecutionAgent: {symbol} already open, skipping")
            return

        # Set leverage
        await self.binance.set_leverage(symbol, leverage)

        # Place entry order
        side = "BUY" if direction == "LONG" else "SELL"
        order_type = self.exec_cfg.get("order_type", "MARKET")

        if order_type == "MARKET":
            order = await self.binance.place_market_order(symbol, side, quantity)
        else:
            slippage = self.exec_cfg.get("limit_order_slippage", 0.05) / 100
            price = trade.proposal.entry_price
            limit_price = price * (1 + slippage) if side == "BUY" else price * (1 - slippage)
            order = await self.binance.place_limit_order(symbol, side, quantity, limit_price)

        if not order or not order.get("orderId"):
            logger.error(f"ExecutionAgent: failed to open {symbol}")
            await self.telegram.send_error("ExecutionAgent", f"Failed to open {symbol} order")
            return

        order_id = str(order.get("orderId"))
        execution_price = float(order.get("avgPrice") or order.get("price") or trade.proposal.entry_price)

        # Place SL
        sl_side = "SELL" if direction == "LONG" else "BUY"
        sl_order = await self.binance.place_stop_loss(symbol, sl_side, quantity, trade.final_sl)
        sl_order_id = str(sl_order.get("orderId")) if sl_order else None

        # Place TP1 (partial close at 50%)
        partial_qty = round(quantity * self.exec_cfg.get("partial_close_at_tp1", 0.5), 3)
        tp_order = await self.binance.place_take_profit(symbol, sl_side, partial_qty, trade.final_tp)
        tp_order_id = str(tp_order.get("orderId")) if tp_order else None

        pos = OpenPosition(
            trade=trade,
            order_id=order_id,
            execution_price=execution_price,
            sl_order_id=sl_order_id,
            tp_order_id=tp_order_id,
            opened_at=time.time(),
            highest_price=execution_price,
            lowest_price=execution_price,
        )
        self._open_positions[symbol] = pos
        self.trades_opened += 1

        trade_info = {
            "symbol": symbol,
            "direction": direction,
            "position_size_usdt": trade.position_size_usdt,
            "leverage": leverage,
            "execution_price": execution_price,
            "order_id": order_id,
        }
        await self.telegram.send_trade_opened(trade_info)
        logger.info(
            f"[ExecutionAgent] OPENED {symbol} {direction} @ {execution_price} "
            f"size=${trade.position_size_usdt:.2f} x{leverage} orderId={order_id}"
        )

    async def _position_monitor(self):
        """Background loop: check positions every N seconds."""
        interval = self.exec_cfg.get("position_check_interval", 10)
        while self.running:
            try:
                if self._open_positions:
                    await self._check_all_positions()
            except Exception as e:
                logger.error(f"Position monitor error: {e}")
            await asyncio.sleep(interval)

    async def _check_all_positions(self):
        # Sync with actual Binance positions
        binance_positions = {
            p["symbol"]: p
            for p in await self.binance.get_open_positions()
        }

        for symbol, pos in list(self._open_positions.items()):
            if symbol not in binance_positions:
                # Position closed externally (SL/TP hit)
                await self._handle_closed_position(pos, "sl_tp_hit")
                continue

            bp = binance_positions[symbol]
            current_price = float(bp.get("markPrice", pos.execution_price))

            # Update price extremes for trailing
            if pos.direction == "LONG":
                pos.highest_price = max(pos.highest_price, current_price)
            else:
                pos.lowest_price = min(pos.lowest_price, current_price)

            # Check timeout
            max_hold = self.exec_cfg.get("max_hold_time_hours", 48)
            if pos.age_hours >= max_hold:
                logger.info(f"[ExecutionAgent] Timeout close: {symbol}")
                await self._close_position(pos, "timeout")
                continue

            # Breakeven logic
            if not pos.moved_to_breakeven:
                await self._check_breakeven(pos, current_price)

            # Trailing stop
            await self._check_trailing_stop(pos, current_price)

    async def _check_breakeven(self, pos: OpenPosition, current_price: float):
        breakeven_r = self.exec_cfg.get("breakeven_trigger_r", 1.0)
        entry = pos.execution_price
        sl = pos.trade.final_sl
        risk = abs(entry - sl)
        target_price = entry + breakeven_r * risk if pos.direction == "LONG" else entry - breakeven_r * risk

        be_triggered = (
            (pos.direction == "LONG" and current_price >= target_price) or
            (pos.direction == "SHORT" and current_price <= target_price)
        )

        if be_triggered:
            # Cancel old SL and place breakeven SL
            if pos.sl_order_id:
                await self.binance.cancel_order(pos.symbol, int(pos.sl_order_id))
            sl_side = "SELL" if pos.direction == "LONG" else "BUY"
            be_sl = entry * 1.0005 if pos.direction == "LONG" else entry * 0.9995
            qty = pos.trade.position_size_coins
            new_sl = await self.binance.place_stop_loss(pos.symbol, sl_side, qty, be_sl)
            if new_sl:
                pos.sl_order_id = str(new_sl.get("orderId"))
                pos.moved_to_breakeven = True
                logger.info(f"[ExecutionAgent] Breakeven SL set for {pos.symbol} @ {be_sl:.4f}")

    async def _check_trailing_stop(self, pos: OpenPosition, current_price: float):
        if not pos.moved_to_breakeven:
            return

        trail_pct = self.exec_cfg.get("trailing_stop_pct", 1.5) / 100

        if pos.direction == "LONG":
            new_sl = pos.highest_price * (1 - trail_pct)
            current_sl_price = pos.trade.final_sl if not pos.moved_to_breakeven else pos.execution_price
            if new_sl > current_sl_price + (pos.execution_price * 0.001):
                if pos.sl_order_id:
                    await self.binance.cancel_order(pos.symbol, int(pos.sl_order_id))
                sl_side = "SELL"
                qty = pos.trade.position_size_coins
                new_order = await self.binance.place_stop_loss(pos.symbol, sl_side, qty, new_sl)
                if new_order:
                    pos.sl_order_id = str(new_order.get("orderId"))
        else:
            new_sl = pos.lowest_price * (1 + trail_pct)
            current_sl_price = pos.trade.final_sl if not pos.moved_to_breakeven else pos.execution_price
            if new_sl < current_sl_price - (pos.execution_price * 0.001):
                if pos.sl_order_id:
                    await self.binance.cancel_order(pos.symbol, int(pos.sl_order_id))
                sl_side = "BUY"
                qty = pos.trade.position_size_coins
                new_order = await self.binance.place_stop_loss(pos.symbol, sl_side, qty, new_sl)
                if new_order:
                    pos.sl_order_id = str(new_order.get("orderId"))

    async def _close_position(self, pos: OpenPosition, reason: str):
        """Force-close position at market."""
        # Cancel all pending orders first
        await self.binance.cancel_all_orders(pos.symbol)
        # Get current position amount from Binance
        binance_pos = await self._get_binance_position(pos.symbol)
        if binance_pos:
            position_amt = float(binance_pos.get("positionAmt", 0))
            if position_amt != 0:
                await self.binance.close_position_market(pos.symbol, position_amt)
        await self._handle_closed_position(pos, reason)

    async def _handle_closed_position(self, pos: OpenPosition, reason: str):
        """Record closed trade and notify."""
        exit_price = await self._get_current_price(pos.symbol)
        entry = pos.execution_price
        size = pos.trade.position_size_usdt

        if pos.direction == "LONG":
            pnl_pct = (exit_price - entry) / entry * 100
        else:
            pnl_pct = (entry - exit_price) / entry * 100
        pnl_usdt = size * pnl_pct / 100 * pos.trade.leverage

        duration_h = pos.age_hours
        duration_str = f"{duration_h:.1f}h"

        closed = ClosedTrade(
            symbol=pos.symbol,
            direction=pos.direction,
            entry_price=entry,
            exit_price=exit_price,
            position_size_usdt=size,
            pnl_usdt=round(pnl_usdt, 2),
            pnl_percent=round(pnl_pct, 2),
            close_reason=reason,
            duration=duration_str,
            opened_at=pos.opened_at,
            closed_at=time.time(),
            order_id=pos.order_id,
        )

        if pos.symbol in self._open_positions:
            del self._open_positions[pos.symbol]

        self.total_pnl += pnl_usdt
        self.trades_closed += 1

        self.risk_agent.notify_position_closed(pos.symbol, pnl_usdt)
        await self.closed_trades_queue.put(closed)
        await self.telegram.send_trade_closed(closed.__dict__)

        logger.info(
            f"[ExecutionAgent] CLOSED {pos.symbol} {pos.direction}: "
            f"PnL=${pnl_usdt:.2f} ({pnl_pct:.2f}%) reason={reason}"
        )

    async def _get_binance_position(self, symbol: str) -> Optional[dict]:
        positions = await self.binance.get_open_positions()
        for p in positions:
            if p.get("symbol") == symbol:
                return p
        return None

    async def _get_current_price(self, symbol: str) -> float:
        ticker = await self.binance.get_futures_ticker(symbol)
        return float(ticker.get("price", 0)) if ticker else 0.0

    def get_open_positions_summary(self) -> list[dict]:
        result = []
        for symbol, pos in self._open_positions.items():
            result.append({
                "symbol": symbol,
                "direction": pos.direction,
                "entry_price": pos.execution_price,
                "size_usdt": pos.trade.position_size_usdt,
                "leverage": pos.trade.leverage,
                "opened_at": pos.opened_at,
                "age_hours": round(pos.age_hours, 2),
                "moved_to_be": pos.moved_to_breakeven,
            })
        return result
