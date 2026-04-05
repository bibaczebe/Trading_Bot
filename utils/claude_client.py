"""
Claude API Wrapper — used by Research and Prediction agents.
"""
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

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
    def ask(self, system_prompt: str, user_message: str) -> str:
        """Send a message to Claude and return the text response."""
        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system_prompt,
                messages=[{"role": "user", "content": user_message}],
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
            raw = self.ask(system, user)
            import json
            # Extract JSON from response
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
            raw = self.ask(system, user)
            import json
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
            raw = self.ask(system, user)
            import json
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
