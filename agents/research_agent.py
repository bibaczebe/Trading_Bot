"""
AGENT 2 — RESEARCH AGENT
Analyzes news sentiment from RSS feeds and NewsAPI.
Sends enriched signal (with sentiment score) to Prediction Agent.
"""
import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from agents.scan_agent import MarketSignal
from utils.rss_parser import RSSParser
from utils.claude_client import ClaudeClient

logger = logging.getLogger(__name__)


@dataclass
class SentimentResult:
    symbol: str
    sentiment_score: float          # -100 to +100
    sentiment_label: str            # very_negative | negative | neutral | positive | very_positive
    top_headlines: list[str]
    summary: str
    key_themes: list[str]
    articles_analyzed: int
    timestamp: float
    divergence: str = ""            # narrative vs price

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class EnrichedSignal:
    market_signal: MarketSignal
    sentiment: SentimentResult

    def to_dict(self) -> dict:
        d = self.market_signal.to_dict()
        d["sentiment"] = self.sentiment.to_dict()
        return d


class ResearchAgent:
    def __init__(
        self,
        config: dict,
        rss_parser: RSSParser,
        claude: ClaudeClient,
        input_queue: asyncio.Queue,
        output_queue: asyncio.Queue,
    ):
        self.config = config
        self.rss = rss_parser
        self.claude = claude
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.research_cfg = config.get("research", {})
        self.running = False
        self.status = "idle"
        self.signals_processed: int = 0
        self._news_cache: dict = {}           # symbol -> (timestamp, SentimentResult)
        self._cache_ttl: int = self.research_cfg.get("rss_fetch_interval_minutes", 15) * 60
        self._all_articles: list = []
        self._articles_last_fetched: float = 0

    async def run(self):
        self.running = True
        self.status = "running"
        logger.info("ResearchAgent started.")
        # Pre-fetch news in background
        asyncio.create_task(self._background_news_fetcher())
        while self.running:
            try:
                signal: MarketSignal = await asyncio.wait_for(
                    self.input_queue.get(), timeout=5.0
                )
                self.status = "analyzing"
                enriched = await self._process_signal(signal)
                if enriched:
                    await self.output_queue.put(enriched)
                    self.signals_processed += 1
                self.status = "waiting"
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"ResearchAgent error: {e}", exc_info=True)
                self.status = "error"
                await asyncio.sleep(2)

    async def stop(self):
        self.running = False
        self.status = "stopped"

    async def _background_news_fetcher(self):
        """Periodically refresh news articles in background."""
        while self.running:
            try:
                interval = self.research_cfg.get("rss_fetch_interval_minutes", 15) * 60
                if time.time() - self._articles_last_fetched >= interval:
                    logger.info("ResearchAgent: refreshing news feeds...")
                    self._all_articles = await self.rss.fetch_all_rss(
                        max_age_hours=self.research_cfg.get("sentiment_window_hours", 24)
                    )
                    self._articles_last_fetched = time.time()
                    logger.info(f"ResearchAgent: {len(self._all_articles)} articles cached")
            except Exception as e:
                logger.error(f"Background news fetch error: {e}")
            await asyncio.sleep(60)

    async def _process_signal(self, signal: MarketSignal) -> Optional[EnrichedSignal]:
        symbol = signal.symbol

        # Check cache
        if symbol in self._news_cache:
            cached_ts, cached_result = self._news_cache[symbol]
            if time.time() - cached_ts < self._cache_ttl:
                logger.debug(f"ResearchAgent: using cached sentiment for {symbol}")
                return EnrichedSignal(market_signal=signal, sentiment=cached_result)

        # Filter articles relevant to this symbol
        relevant = self.rss.filter_by_symbol(self._all_articles, symbol)

        # Supplement with NewsAPI
        coin = symbol.replace("USDT", "")
        newsapi_articles = await asyncio.get_event_loop().run_in_executor(
            None, lambda: self.rss.fetch_newsapi(f"{coin} crypto", max_results=5)
        )
        relevant.extend(newsapi_articles)

        if not relevant:
            logger.info(f"ResearchAgent: no relevant articles for {symbol}, using neutral")
            sentiment = SentimentResult(
                symbol=symbol,
                sentiment_score=0,
                sentiment_label="neutral",
                top_headlines=[],
                summary="No relevant news found.",
                key_themes=[],
                articles_analyzed=0,
                timestamp=time.time(),
            )
        else:
            # Sort by recency and cap
            relevant.sort(key=lambda a: a.published_at, reverse=True)
            max_articles = self.research_cfg.get("max_articles_per_feed", 5) * 2
            relevant = relevant[:max_articles]

            headlines = self.rss.get_headlines(relevant)

            # Run Claude sentiment analysis in executor (sync call)
            claude_result = await asyncio.get_event_loop().run_in_executor(
                None, lambda: self.claude.analyze_sentiment(headlines, symbol)
            )

            score = float(claude_result.get("score", 0))
            label = claude_result.get("sentiment_label", "neutral")
            summary = claude_result.get("summary", "")
            themes = claude_result.get("key_themes", [])

            # Price divergence detection
            price_change_pct = 0
            if signal.indicator_snapshot:
                try:
                    stats = {}
                    price_change_pct = 0
                except Exception:
                    pass

            divergence = self._detect_divergence(score, signal.direction)

            sentiment = SentimentResult(
                symbol=symbol,
                sentiment_score=score,
                sentiment_label=label,
                top_headlines=headlines[:5],
                summary=summary,
                key_themes=themes,
                articles_analyzed=len(relevant),
                timestamp=time.time(),
                divergence=divergence,
            )

        # Cache result
        self._news_cache[symbol] = (time.time(), sentiment)

        logger.info(
            f"[ResearchAgent] {symbol}: sentiment={sentiment.sentiment_score:.0f} "
            f"({sentiment.sentiment_label}), articles={sentiment.articles_analyzed}"
        )
        return EnrichedSignal(market_signal=signal, sentiment=sentiment)

    def _detect_divergence(self, sentiment_score: float, price_direction: str) -> str:
        """Detect if news sentiment diverges from price movement direction."""
        if sentiment_score > 30 and price_direction == "SHORT":
            return "bullish_news_bearish_price"
        elif sentiment_score < -30 and price_direction == "LONG":
            return "bearish_news_bullish_price"
        return "aligned"
