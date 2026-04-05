"""
AGENT 4 — RISK AGENT
Validates trade proposals against risk rules.
Calculates position size, leverage, final SL/TP.
"""
import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Optional

from agents.prediction_agent import TradeProposal
from utils.binance_client import BinanceClient
from utils.telegram_notifier import TelegramNotifier

logger = logging.getLogger(__name__)


@dataclass
class ApprovedTrade:
    proposal: TradeProposal
    position_size_usdt: float
    position_size_coins: float
    leverage: int
    final_sl: float
    final_tp: float
    final_tp2: float            # Second take profit (partial close)
    account_balance: float
    risk_usdt: float            # Dollar risk on this trade
    approved: bool = True

    def to_dict(self) -> dict:
        d = {
            "symbol": self.proposal.symbol,
            "direction": self.proposal.direction,
            "confidence": self.proposal.confidence,
            "entry_price": self.proposal.entry_price,
            "final_sl": self.final_sl,
            "final_tp": self.final_tp,
            "final_tp2": self.final_tp2,
            "position_size_usdt": self.position_size_usdt,
            "position_size_coins": self.position_size_coins,
            "leverage": self.leverage,
            "account_balance": self.account_balance,
            "risk_usdt": self.risk_usdt,
            "risk_reward": self.proposal.risk_reward,
            "reasoning": self.proposal.reasoning_text,
            "timestamp": self.proposal.timestamp,
        }
        return d


class RiskAgent:
    def __init__(
        self,
        config: dict,
        binance: BinanceClient,
        telegram: TelegramNotifier,
        input_queue: asyncio.Queue,
        output_queue: asyncio.Queue,
    ):
        self.config = config
        self.binance = binance
        self.telegram = telegram
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.risk_cfg = config.get("risk", {})
        self.running = False
        self.status = "idle"
        self.approved_count: int = 0
        self.rejected_count: int = 0
        self._open_positions: dict = {}   # symbol -> ApprovedTrade
        self._daily_pnl: float = 0.0
        self._daily_reset_ts: float = time.time()

    async def run(self):
        self.running = True
        self.status = "running"
        logger.info("RiskAgent started.")
        while self.running:
            try:
                proposal: TradeProposal = await asyncio.wait_for(
                    self.input_queue.get(), timeout=5.0
                )
                self.status = "evaluating"
                approved = await self._evaluate(proposal)
                if approved:
                    await self.output_queue.put(approved)
                    self._open_positions[proposal.symbol] = approved
                    self.approved_count += 1
                    logger.info(
                        f"[RiskAgent] APPROVED {proposal.symbol}: "
                        f"size=${approved.position_size_usdt:.2f} "
                        f"leverage=x{approved.leverage}"
                    )
                else:
                    self.rejected_count += 1
                self.status = "waiting"
            except asyncio.TimeoutError:
                self._check_daily_reset()
                continue
            except Exception as e:
                logger.error(f"RiskAgent error: {e}", exc_info=True)
                self.status = "error"
                await asyncio.sleep(2)

    async def stop(self):
        self.running = False
        self.status = "stopped"

    def notify_position_closed(self, symbol: str, pnl_usdt: float):
        """Called by Execution Agent when a position closes."""
        if symbol in self._open_positions:
            del self._open_positions[symbol]
        self._daily_pnl += pnl_usdt

    def _check_daily_reset(self):
        now = time.time()
        if now - self._daily_reset_ts >= 86400:
            logger.info(f"RiskAgent: daily reset. Yesterday PnL: ${self._daily_pnl:.2f}")
            self._daily_pnl = 0.0
            self._daily_reset_ts = now

    async def _evaluate(self, proposal: TradeProposal) -> Optional[ApprovedTrade]:
        symbol = proposal.symbol

        # ── Check 1: Max open positions ────────────────────────────────────
        max_pos = self.risk_cfg.get("max_open_positions", 3)
        open_count = len(self._open_positions)
        if open_count >= max_pos:
            reason = f"Max open positions reached ({open_count}/{max_pos})"
            await self._block(symbol, reason)
            return None

        # ── Check 2: Already have this symbol open ──────────────────────────
        if symbol in self._open_positions:
            reason = f"Position already open for {symbol}"
            await self._block(symbol, reason)
            return None

        # ── Check 3: Min RR ratio ──────────────────────────────────────────
        min_rr = self.risk_cfg.get("min_risk_reward_ratio", 2.0)
        if proposal.risk_reward < min_rr:
            reason = f"RR {proposal.risk_reward:.2f} < minimum {min_rr}"
            await self._block(symbol, reason)
            return None

        # ── Check 4: Daily drawdown limit ─────────────────────────────────
        max_dd = self.risk_cfg.get("max_daily_drawdown", 0.05)
        account = await self.binance.get_futures_account()
        total_wallet = float(account.get("totalWalletBalance", 0)) or 1
        dd_pct = abs(self._daily_pnl) / total_wallet if self._daily_pnl < 0 else 0
        if dd_pct >= max_dd:
            reason = f"Daily drawdown {dd_pct*100:.1f}% >= max {max_dd*100:.0f}%"
            await self._block(symbol, reason)
            return None

        # ── Get account balance ────────────────────────────────────────────
        balance = await self.binance.get_usdt_balance()
        if balance <= 0:
            await self._block(symbol, "Zero USDT balance")
            return None

        # ── Position sizing ────────────────────────────────────────────────
        max_risk_pct = self.risk_cfg.get("max_risk_per_trade", 0.02)

        if self.risk_cfg.get("use_kelly", True):
            confidence_fraction = proposal.confidence / 100
            kelly = confidence_fraction - (1 - confidence_fraction) / max(proposal.risk_reward, 1)
            kelly_fraction = self.risk_cfg.get("kelly_fraction", 0.25)
            risk_pct = max(0, min(kelly * kelly_fraction, max_risk_pct))
        else:
            risk_pct = max_risk_pct

        risk_usdt = balance * risk_pct
        entry = proposal.entry_price
        sl = proposal.stop_loss
        sl_dist_pct = abs(entry - sl) / entry

        if sl_dist_pct <= 0:
            await self._block(symbol, "Invalid SL distance (zero)")
            return None

        # Position size in USDT (based on risk amount)
        pos_size_usdt = risk_usdt / sl_dist_pct

        # Cap at a reasonable fraction of balance
        pos_size_usdt = min(pos_size_usdt, balance * 0.3)

        # Determine leverage
        default_lev = self.risk_cfg.get("default_leverage", 5)
        max_lev = self.risk_cfg.get("max_leverage", 10)
        leverage = min(default_lev, max_lev)

        # Position size in coins
        pos_size_coins = round(pos_size_usdt * leverage / entry, 3)
        if pos_size_coins <= 0:
            await self._block(symbol, "Calculated position size is zero")
            return None

        # ── Fine-tune SL/TP with leverage-aware levels ─────────────────────
        final_sl = proposal.stop_loss
        final_tp = proposal.take_profit
        # Second TP at 1.5x first TP distance (partial close)
        tp_dist = abs(final_tp - entry)
        final_tp2 = entry + tp_dist * 1.5 if proposal.direction == "LONG" else entry - tp_dist * 1.5

        return ApprovedTrade(
            proposal=proposal,
            position_size_usdt=round(pos_size_usdt, 2),
            position_size_coins=pos_size_coins,
            leverage=leverage,
            final_sl=round(final_sl, 4),
            final_tp=round(final_tp, 4),
            final_tp2=round(final_tp2, 4),
            account_balance=balance,
            risk_usdt=round(risk_usdt, 2),
        )

    async def _block(self, symbol: str, reason: str):
        logger.info(f"[RiskAgent] BLOCKED {symbol}: {reason}")
        await self.telegram.send_risk_blocked(reason, symbol)
