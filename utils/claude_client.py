"""
Claude API Wrapper — used by Research and Prediction agents.
Tracks token usage per call type so you can monitor API costs.
"""
import json
import logging
from typing import Optional
import anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


class ClaudeClient:
    def __init__(self, api_key: str, model: str = "claude-sonnet-4-6",
                 max_tokens: int = 1024, temperature: float = 0.3):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        # ── Token usage tracking ──────────────────────────────────────────
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_calls: int = 0
        self.calls_by_type: dict = {"sentiment": 0, "prediction": 0, "postmortem": 0}
        self.tokens_by_type: dict = {
            "sentiment":  {"in": 0, "out": 0},
            "prediction": {"in": 0, "out": 0},
            "postmortem": {"in": 0, "out": 0},
        }

    def get_usage_report(self) -> dict:
        """Return current token usage summary."""
        # claude-sonnet-4-6 pricing (per 1M tokens, as of 2025)
        PRICE_IN  = 3.0   # $3 per 1M input tokens
        PRICE_OUT = 15.0  # $15 per 1M output tokens
        cost_usd = (
            self.total_input_tokens  / 1_000_000 * PRICE_IN +
            self.total_output_tokens / 1_000_000 * PRICE_OUT
        )
        return {
            "total_calls": self.total_calls,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "estimated_cost_usd": round(cost_usd, 6),
            "calls_by_type": self.calls_by_type,
            "tokens_by_type": self.tokens_by_type,
        }

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
    def ask(self, system_prompt: str, user_message: str, call_type: str = "other") -> str:
        """Send a message to Claude and return the text response."""
        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system_prompt,
                messages=[{"role": "user", "content": user_message}],
            )
            # Track usage
            usage = message.usage
            in_tok  = usage.input_tokens
            out_tok = usage.output_tokens
            self.total_input_tokens  += in_tok
            self.total_output_tokens += out_tok
            self.total_calls += 1
            self.calls_by_type[call_type] = self.calls_by_type.get(call_type, 0) + 1
            if call_type not in self.tokens_by_type:
                self.tokens_by_type[call_type] = {"in": 0, "out": 0}
            self.tokens_by_type[call_type]["in"]  += in_tok
            self.tokens_by_type[call_type]["out"] += out_tok

            logger.info(
                f"[Claude/{call_type}] in={in_tok} out={out_tok} | "
                f"session total: calls={self.total_calls} "
                f"in={self.total_input_tokens} out={self.total_output_tokens} "
                f"≈${self.get_usage_report()['estimated_cost_usd']:.4f}"
            )
            return message.content[0].text
        except anthropic.APIError as e:
            logger.error(f"Claude API error: {e}")
            raise

    def analyze_sentiment(self, headlines: list[str], symbol: str) -> dict:
        """
        Ask Claude to score sentiment from a list of news headlines.
        Returns: {score: int, summary: str, key_themes: list}
        """
        system = (
            "You are a crypto market sentiment analyst. "
            "Analyze news headlines and return ONLY a JSON object with these fields:\n"
            '{"score": <integer from -100 to +100>, '
            '"summary": "<2-3 sentence summary>", '
            '"key_themes": ["<theme1>", "<theme2>", "<theme3>"], '
            '"sentiment_label": "<very_negative|negative|neutral|positive|very_positive>"}'
        )
        news_text = "\n".join([f"- {h}" for h in headlines[:20]])
        user = (
            f"Analyze sentiment for {symbol} based on these recent headlines:\n"
            f"{news_text}\n\n"
            f"Return ONLY valid JSON."
        )
        try:
            raw = self.ask(system, user, call_type="sentiment")
            start = raw.find("{")
            end = raw.rfind("}") + 1
            return json.loads(raw[start:end])
        except Exception as e:
            logger.error(f"Claude sentiment parse error: {e}")
            return {"score": 0, "summary": "Analysis failed.", "key_themes": [], "sentiment_label": "neutral"}

    def predict_price_direction(self, context: dict) -> dict:
        """
        Ask Claude to estimate trade probability given full market context.
        Returns: {confidence: int, direction: str, reasoning: str, risk_factors: list}
        """
        system = (
            "You are an expert quantitative crypto trader with deep knowledge of "
            "technical analysis, market microstructure, and sentiment. "
            "Given the market data, return ONLY a JSON object:\n"
            '{"confidence": <0-100>, '
            '"direction": "<LONG|SHORT|NEUTRAL>", '
            '"reasoning": "<concise 2-3 sentence justification>", '
            '"risk_factors": ["<risk1>", "<risk2>"]}'
        )
        user = (
            f"Symbol: {context.get('symbol')}\n"
            f"Current Price: {context.get('price')}\n"
            f"Timeframe: {context.get('timeframe')}\n"
            f"RSI(14): {context.get('rsi')}\n"
            f"MACD: {context.get('macd')}\n"
            f"EMA20: {context.get('ema20')}, EMA50: {context.get('ema50')}, EMA200: {context.get('ema200')}\n"
            f"Bollinger Bands: Upper={context.get('bb_upper')}, Lower={context.get('bb_lower')}\n"
            f"VWAP: {context.get('vwap')}\n"
            f"Volume spike: {context.get('volume_spike')}\n"
            f"Sentiment score: {context.get('sentiment_score')}\n"
            f"Sentiment label: {context.get('sentiment_label')}\n"
            f"XGBoost prediction: {context.get('xgboost_direction')} @ {context.get('xgboost_confidence')}%\n"
            f"Market context: {context.get('market_context', 'N/A')}\n\n"
            f"Based on ALL the above data, what is your LONG/SHORT/NEUTRAL call with confidence? "
            f"Return ONLY valid JSON."
        )
        try:
            raw = self.ask(system, user, call_type="prediction")
            start = raw.find("{")
            end = raw.rfind("}") + 1
            return json.loads(raw[start:end])
        except Exception as e:
            logger.error(f"Claude prediction parse error: {e}")
            return {"confidence": 0, "direction": "NEUTRAL", "reasoning": "Analysis failed.", "risk_factors": []}

    def postmortem_analysis(self, trade: dict) -> dict:
        """
        Analyze a losing trade and generate a 5-point postmortem.
        Returns: {points: list[str], agent_at_fault: str, param_to_optimize: str}
        """
        system = (
            "You are a trading performance analyst. Analyze this losing trade "
            "and provide a concise 5-point postmortem. Return ONLY JSON:\n"
            '{"points": ["<point1>", "<point2>", "<point3>", "<point4>", "<point5>"], '
            '"agent_at_fault": "<scan|research|prediction|risk|execution>", '
            '"param_to_optimize": "<parameter name>", '
            '"lesson": "<one sentence key takeaway>"}'
        )
        user = f"Analyze this losing trade:\n{trade}\nReturn ONLY valid JSON."
        try:
            raw = self.ask(system, user, call_type="postmortem")
            start = raw.find("{")
            end = raw.rfind("}") + 1
            return json.loads(raw[start:end])
        except Exception as e:
            logger.error(f"Claude postmortem parse error: {e}")
            return {
                "points": ["Analysis failed."],
                "agent_at_fault": "unknown",
                "param_to_optimize": "N/A",
                "lesson": "N/A",
            }
