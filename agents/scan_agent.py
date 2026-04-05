"""
AGENT 1 — SCAN AGENT
Monitors Binance Futures markets in real-time.
Detects: volume spikes, unusual price moves, whale orders.
Outputs flagged signals to downstream agents via asyncio.Queue.
"""
import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Optional
import pandas as pd

from utils.binance_client import BinanceClient
from utils.indicators import (
    klines_to_df, compute_indicators, detect_volume_spike, detect_unusual_move
)

logger = logging.getLogger(__name__)


@dataclass
class MarketSignal:
    symbol: str
    direction: str          # "LONG" | "SHORT" | "NEUTRAL"
    signal_strength: float  # 0-100
    timestamp: float
    reason: str
    price: float
    volume_24h: float
    volume_spike: bool
    unusual_move: bool
    indicator_snapshot: Optional[object] = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {
            "symbol": self.symbol,
            "direction": self.direction,
            "signal_strength": self.signal_strength,
            "timestamp": self.timestamp,
            "reason": self.reason,
            "price": self.price,
            "volume_24h": self.volume_24h,
            "volume_spike": self.volume_spike,
            "unusual_move": self.unusual_move,
        }
        if self.indicator_snapshot:
            d["indicators"] = self.indicator_snapshot.to_dict()
        d.update(self.extra)
        return d


class ScanAgent:
    def __init__(self, config: dict, binance: BinanceClient, output_queue: asyncio.Queue):
        self.config = config
        self.binance = binance
        self.output_queue = output_queue
        self.symbols: list[str] = config.get("symbols", ["BTCUSDT", "ETHUSDT"])
        self.scan_cfg = config.get("scan", {})
        self.ind_cfg = config.get("indicators", {})
        self.running = False
        self.status = "idle"
        self.last_scan_time: float = 0
        self.signals_sent: int = 0

    async def run(self):
        self.running = True
        self.status = "running"
        logger.info("ScanAgent started.")
        interval = self.scan_cfg.get("interval_seconds", 30)
        while self.running:
            try:
                self.status = "scanning"
                await self._scan_all_symbols()
                self.last_scan_time = time.time()
                self.status = "waiting"
            except Exception as e:
                logger.error(f"ScanAgent error: {e}", exc_info=True)
                self.status = "error"
            await asyncio.sleep(interval)

    async def stop(self):
        self.running = False
        self.status = "stopped"
        logger.info("ScanAgent stopped.")

    async def _scan_all_symbols(self):
        tasks = [self._scan_symbol(sym) for sym in self.symbols]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, MarketSignal):
                await self.output_queue.put(result)
                self.signals_sent += 1
                logger.info(
                    f"[ScanAgent] Signal: {result.symbol} {result.direction} "
                    f"strength={result.signal_strength:.1f} reason='{result.reason}'"
                )

    async def _scan_symbol(self, symbol: str) -> Optional[MarketSignal]:
        try:
            ticker_24h = await self.binance.get_24h_stats(symbol)
            if not ticker_24h:
                return None

            volume_24h = float(ticker_24h.get("quoteVolume", 0))
            min_volume = self.scan_cfg.get("min_volume_24h_usdt", 10_000_000)
            if volume_24h < min_volume:
                logger.debug(f"{symbol}: volume {volume_24h:.0f} below threshold")
                return None

            # Check spread
            order_book = await self.binance.get_order_book(symbol, limit=5)
            spread_pct = self._calc_spread_pct(order_book)
            max_spread = self.scan_cfg.get("max_spread_pct", 0.1)
            if spread_pct > max_spread:
                return None

            # Get klines for indicator calc
            klines = await self.binance.get_futures_klines(symbol, "15m", limit=200)
            if len(klines) < 50:
                return None

            df = klines_to_df(klines)
            snap = compute_indicators(
                df, symbol, "15m",
                rsi_period=self.ind_cfg.get("rsi_period", 14),
                macd_fast=self.ind_cfg.get("macd_fast", 12),
                macd_slow=self.ind_cfg.get("macd_slow", 26),
                macd_signal_period=self.ind_cfg.get("macd_signal", 9),
                bb_period=self.ind_cfg.get("bb_period", 20),
                bb_std=self.ind_cfg.get("bb_std", 2.0),
                ema_periods=self.ind_cfg.get("ema_periods", [20, 50, 200]),
            )
            if snap is None:
                return None

            volume_spike = detect_volume_spike(
                df, self.scan_cfg.get("volume_spike_threshold", 2.0)
            )
            unusual_move = detect_unusual_move(
                df, self.scan_cfg.get("price_move_threshold", 0.5)
            )

            # Calculate signal
            direction, strength, reason = self._evaluate_signal(
                snap, volume_spike, unusual_move, ticker_24h
            )

            if direction == "NEUTRAL" and strength < 30:
                return None

            return MarketSignal(
                symbol=symbol,
                direction=direction,
                signal_strength=strength,
                timestamp=time.time(),
                reason=reason,
                price=snap.close,
                volume_24h=volume_24h,
                volume_spike=volume_spike,
                unusual_move=unusual_move,
                indicator_snapshot=snap,
            )
        except Exception as e:
            logger.error(f"_scan_symbol {symbol}: {e}")
            return None

    def _calc_spread_pct(self, order_book: dict) -> float:
        try:
            best_bid = float(order_book["bids"][0][0])
            best_ask = float(order_book["asks"][0][0])
            return (best_ask - best_bid) / best_bid * 100
        except Exception:
            return 0.0

    def _evaluate_signal(
        self, snap, volume_spike: bool, unusual_move: bool, ticker_24h: dict
    ) -> tuple[str, float, str]:
        """Score indicators and return (direction, strength, reason)."""
        bullish = 0
        bearish = 0
        reasons = []

        # RSI signals
        if snap.rsi is not None:
            if snap.rsi < 30:
                bullish += 25
                reasons.append(f"RSI oversold ({snap.rsi:.1f})")
            elif snap.rsi > 70:
                bearish += 25
                reasons.append(f"RSI overbought ({snap.rsi:.1f})")
            elif snap.rsi > 55:
                bullish += 10
            elif snap.rsi < 45:
                bearish += 10

        # MACD crossover
        if snap.macd is not None and snap.macd_signal is not None:
            if snap.macd > snap.macd_signal and snap.macd_hist and snap.macd_hist > 0:
                bullish += 20
                reasons.append("MACD bullish cross")
            elif snap.macd < snap.macd_signal and snap.macd_hist and snap.macd_hist < 0:
                bearish += 20
                reasons.append("MACD bearish cross")

        # EMA trend
        if snap.ema20 and snap.ema50 and snap.ema200:
            if snap.trend == "uptrend":
                bullish += 20
                reasons.append("EMA uptrend")
            elif snap.trend == "downtrend":
                bearish += 20
                reasons.append("EMA downtrend")

        # Price vs VWAP
        if snap.vwap:
            if snap.close > snap.vwap * 1.002:
                bullish += 10
            elif snap.close < snap.vwap * 0.998:
                bearish += 10

        # Bollinger Band squeeze / breakout
        if snap.bb_pct is not None:
            if snap.bb_pct > 1.0:
                bearish += 15
                reasons.append("BB breakout upward (reversal risk)")
            elif snap.bb_pct < 0.0:
                bullish += 15
                reasons.append("BB breakout downward (reversal)")

        # Volume spike boost
        if volume_spike:
            reasons.append("Volume spike")
            if bullish > bearish:
                bullish += 15
            elif bearish > bullish:
                bearish += 15

        # Unusual move boost
        if unusual_move:
            reasons.append("Unusual price move")

        # 24h price change direction
        try:
            price_change_pct = float(ticker_24h.get("priceChangePercent", 0))
            if price_change_pct > 3:
                bullish += 10
            elif price_change_pct < -3:
                bearish += 10
        except Exception:
            pass

        # Determine direction and strength
        if bullish > bearish and bullish >= 30:
            direction = "LONG"
            strength = min(bullish, 100)
        elif bearish > bullish and bearish >= 30:
            direction = "SHORT"
            strength = min(bearish, 100)
        else:
            direction = "NEUTRAL"
            strength = max(bullish, bearish)

        reason_str = "; ".join(reasons) if reasons else "No strong signal"
        return direction, float(strength), reason_str
