"""
AGENT 3 — PREDICTION AGENT
Combines XGBoost ML model + Claude LLM to generate trade proposals.
Minimum confidence >= 65% to pass signal downstream.
"""
import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Optional
import joblib
import numpy as np
import pandas as pd

from agents.research_agent import EnrichedSignal
from utils.claude_client import ClaudeClient
from utils.indicators import compute_features_for_ml, IndicatorSnapshot

logger = logging.getLogger(__name__)


@dataclass
class TradeProposal:
    symbol: str
    direction: str              # "LONG" | "SHORT"
    confidence: float           # 0-100
    entry_price: float
    stop_loss: float
    take_profit: float
    risk_reward: float
    reasoning_text: str
    xgboost_confidence: float
    llm_confidence: float
    sentiment_score: float
    timestamp: float
    signal_data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class PredictionAgent:
    def __init__(
        self,
        config: dict,
        claude: ClaudeClient,
        input_queue: asyncio.Queue,
        output_queue: asyncio.Queue,
    ):
        self.config = config
        self.claude = claude
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.pred_cfg = config.get("prediction", {})
        self.ind_cfg = config.get("indicators", {})
        self.running = False
        self.status = "idle"
        self.proposals_made: int = 0
        self.proposals_rejected: int = 0
        self._model = None
        self._load_model()

    def _load_model(self):
        model_path = self.pred_cfg.get("xgboost_model_path", "models/xgboost_model.pkl")
        if os.path.exists(model_path):
            try:
                self._model = joblib.load(model_path)
                logger.info(f"XGBoost model loaded from {model_path}")
            except Exception as e:
                logger.warning(f"Failed to load XGBoost model: {e}")
        else:
            logger.warning("XGBoost model not found. Will use rules-based fallback.")

    async def run(self):
        self.running = True
        self.status = "running"
        logger.info("PredictionAgent started.")
        while self.running:
            try:
                enriched: EnrichedSignal = await asyncio.wait_for(
                    self.input_queue.get(), timeout=5.0
                )
                self.status = "predicting"
                proposal = await self._process(enriched)
                if proposal:
                    await self.output_queue.put(proposal)
                    self.proposals_made += 1
                    logger.info(
                        f"[PredictionAgent] APPROVED {proposal.symbol} {proposal.direction} "
                        f"conf={proposal.confidence:.1f}%"
                    )
                else:
                    self.proposals_rejected += 1
                self.status = "waiting"
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"PredictionAgent error: {e}", exc_info=True)
                self.status = "error"
                await asyncio.sleep(2)

    async def stop(self):
        self.running = False
        self.status = "stopped"

    async def _process(self, enriched: EnrichedSignal) -> Optional[TradeProposal]:
        signal = enriched.market_signal
        sentiment = enriched.sentiment
        snap: IndicatorSnapshot = signal.indicator_snapshot

        if snap is None:
            logger.debug(f"PredictionAgent: no indicators for {signal.symbol}")
            return None

        # ── XGBoost prediction ─────────────────────────────────────────────
        features = compute_features_for_ml(snap, sentiment.sentiment_score)
        xgb_direction, xgb_confidence = self._xgboost_predict(features)

        # ── Claude LLM prediction ──────────────────────────────────────────
        context = {
            "symbol": signal.symbol,
            "price": snap.close,
            "timeframe": "15m",
            "rsi": snap.rsi,
            "macd": snap.macd,
            "ema20": snap.ema20,
            "ema50": snap.ema50,
            "ema200": snap.ema200,
            "bb_upper": snap.bb_upper,
            "bb_lower": snap.bb_lower,
            "vwap": snap.vwap,
            "volume_spike": signal.volume_spike,
            "sentiment_score": sentiment.sentiment_score,
            "sentiment_label": sentiment.sentiment_label,
            "xgboost_direction": xgb_direction,
            "xgboost_confidence": xgb_confidence,
            "market_context": sentiment.summary,
        }
        llm_result = await asyncio.get_event_loop().run_in_executor(
            None, lambda: self.claude.predict_price_direction(context)
        )
        llm_direction = llm_result.get("direction", "NEUTRAL")
        llm_confidence = float(llm_result.get("confidence", 0))
        reasoning = llm_result.get("reasoning", "")

        # ── Blend XGBoost + LLM ────────────────────────────────────────────
        xgb_w = self.pred_cfg.get("xgboost_weight", 0.65)
        llm_w = self.pred_cfg.get("llm_weight", 0.35)

        # Only blend if directions agree
        if xgb_direction == llm_direction and xgb_direction != "NEUTRAL":
            blended_confidence = xgb_w * xgb_confidence + llm_w * llm_confidence
            final_direction = xgb_direction
        elif xgb_direction == "NEUTRAL" and llm_direction != "NEUTRAL":
            blended_confidence = llm_confidence * llm_w
            final_direction = llm_direction
        elif llm_direction == "NEUTRAL" and xgb_direction != "NEUTRAL":
            blended_confidence = xgb_confidence * xgb_w
            final_direction = xgb_direction
        else:
            # Disagreement — use weighted, lower confidence
            blended_confidence = max(xgb_confidence * xgb_w, llm_confidence * llm_w) * 0.6
            final_direction = signal.direction  # Fallback to scan direction

        min_conf = self.pred_cfg.get("min_confidence_threshold", 65)
        if blended_confidence < min_conf or final_direction == "NEUTRAL":
            logger.info(
                f"[PredictionAgent] REJECTED {signal.symbol}: "
                f"conf={blended_confidence:.1f}% < {min_conf}% or NEUTRAL"
            )
            return None

        # ── Entry / SL / TP calculation ────────────────────────────────────
        entry = snap.close
        atr = snap.atr or (entry * 0.005)  # fallback 0.5%

        if final_direction == "LONG":
            sl = entry - 1.5 * atr
            tp1 = entry + 3.0 * atr   # 2:1 RR
        else:
            sl = entry + 1.5 * atr
            tp1 = entry - 3.0 * atr

        rr = abs(tp1 - entry) / max(abs(entry - sl), 0.0001)

        return TradeProposal(
            symbol=signal.symbol,
            direction=final_direction,
            confidence=blended_confidence,
            entry_price=entry,
            stop_loss=sl,
            take_profit=tp1,
            risk_reward=rr,
            reasoning_text=reasoning,
            xgboost_confidence=xgb_confidence,
            llm_confidence=llm_confidence,
            sentiment_score=sentiment.sentiment_score,
            timestamp=time.time(),
            signal_data=enriched.to_dict(),
        )

    def _xgboost_predict(self, features: dict) -> tuple[str, float]:
        """Run XGBoost prediction. Falls back to rule-based if model not loaded."""
        if self._model is not None:
            try:
                feature_order = [
                    "rsi", "macd", "macd_signal", "macd_hist", "bb_pct",
                    "ema20_dist", "ema50_dist", "ema200_dist", "vwap_dist",
                    "volume_ratio", "atr_pct", "sentiment_score",
                    "trend_uptrend", "trend_downtrend",
                ]
                X = np.array([[features.get(f, 0) for f in feature_order]])
                proba = self._model.predict_proba(X)[0]
                # Assume classes: [0=SHORT, 1=LONG]
                if proba[1] > 0.5:
                    return "LONG", float(proba[1] * 100)
                else:
                    return "SHORT", float(proba[0] * 100)
            except Exception as e:
                logger.warning(f"XGBoost predict error: {e}")

        # ── Rules-based fallback ────────────────────────────────────────
        score = 0
        rsi = features.get("rsi", 50)
        macd_hist = features.get("macd_hist", 0)
        ema20_dist = features.get("ema20_dist", 0)
        sentiment = features.get("sentiment_score", 0)
        vol_ratio = features.get("volume_ratio", 1)

        if rsi < 35:
            score += 25
        elif rsi > 65:
            score -= 25
        if macd_hist > 0:
            score += 20
        elif macd_hist < 0:
            score -= 20
        if ema20_dist > 0:
            score += 15
        elif ema20_dist < 0:
            score -= 15
        score += sentiment * 0.2
        if vol_ratio > 2:
            score += 10 if score > 0 else -10

        confidence = min(abs(score), 100)
        direction = "LONG" if score > 0 else "SHORT" if score < 0 else "NEUTRAL"
        return direction, confidence

    def reload_model(self):
        """Reload model from disk (called after re-training)."""
        self._load_model()
