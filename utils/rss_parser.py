"""
RSS & News Parser — fetches articles from RSS feeds and NewsAPI.
"""
import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Optional
import feedparser
import aiohttp
from newsapi import NewsApiClient
from tenacity import retry, stop_after_attempt, wait_fixed

logger = logging.getLogger(__name__)


@dataclass
class Article:
    title: str
    url: str
    source: str
    published_at: float   # Unix timestamp
    summary: str = ""
    content: str = ""
    symbols_mentioned: list = field(default_factory=list)

    @property
    def id(self) -> str:
        return hashlib.md5(self.url.encode()).hexdigest()

    def is_relevant_to(self, symbol: str) -> bool:
        coin = symbol.replace("USDT", "").lower()
        text = (self.title + self.summary + self.content).lower()
        return coin in text or symbol.lower() in text


SYMBOL_KEYWORDS = {
    "BTCUSDT": ["bitcoin", "btc"],
    "ETHUSDT": ["ethereum", "eth"],
    "SOLUSDT": ["solana", "sol"],
    "BNBUSDT": ["binance coin", "bnb"],
    "XRPUSDT": ["ripple", "xrp"],
    "ADAUSDT": ["cardano", "ada"],
}


class RSSParser:
    def __init__(self, feeds: list[dict], newsapi_key: Optional[str] = None):
        self.feeds = feeds  # list of {url, name}
        self._newsapi = NewsApiClient(api_key=newsapi_key) if newsapi_key else None
        self._seen_ids: set = set()

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(5))
    async def _fetch_rss(self, session: aiohttp.ClientSession, feed: dict) -> list[Article]:
        articles = []
        url = feed["url"]
        name = feed.get("name", url)
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                content = await resp.text()
            parsed = feedparser.parse(content)
            for entry in parsed.entries[:10]:
                pub = entry.get("published_parsed")
                ts = time.mktime(pub) if pub else time.time()
                art = Article(
                    title=entry.get("title", ""),
                    url=entry.get("link", ""),
                    source=name,
                    published_at=ts,
                    summary=entry.get("summary", "")[:500],
                )
                if art.id not in self._seen_ids:
                    articles.append(art)
                    self._seen_ids.add(art.id)
        except Exception as e:
            logger.warning(f"RSS fetch failed for {name}: {e}")
        return articles

    async def fetch_all_rss(self, max_age_hours: float = 24) -> list[Article]:
        cutoff = time.time() - max_age_hours * 3600
        all_articles = []
        async with aiohttp.ClientSession(
            headers={"User-Agent": "TradingBot/1.0"}
        ) as session:
            tasks = [self._fetch_rss(session, feed) for feed in self.feeds]
            results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, list):
                for art in result:
                    if art.published_at >= cutoff:
                        all_articles.append(art)
        logger.info(f"RSS: fetched {len(all_articles)} fresh articles")
        return sorted(all_articles, key=lambda a: a.published_at, reverse=True)

    def fetch_newsapi(self, query: str, max_results: int = 10) -> list[Article]:
        if not self._newsapi:
            return []
        try:
            resp = self._newsapi.get_everything(
                q=query,
                language="en",
                sort_by="publishedAt",
                page_size=max_results,
            )
            articles = []
            for item in resp.get("articles", []):
                from datetime import datetime
                try:
                    dt = datetime.fromisoformat(
                        item.get("publishedAt", "").replace("Z", "+00:00")
                    )
                    ts = dt.timestamp()
                except Exception:
                    ts = time.time()
                art = Article(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    source=item.get("source", {}).get("name", "NewsAPI"),
                    published_at=ts,
                    summary=item.get("description", "")[:500],
                    content=item.get("content", "")[:500],
                )
                articles.append(art)
            return articles
        except Exception as e:
            logger.error(f"NewsAPI error for '{query}': {e}")
            return []

    def filter_by_symbol(self, articles: list[Article], symbol: str) -> list[Article]:
        keywords = SYMBOL_KEYWORDS.get(symbol, [symbol.replace("USDT", "").lower()])
        relevant = []
        for art in articles:
            text = (art.title + art.summary + art.content).lower()
            if any(kw in text for kw in keywords) or any(
                kw in text for kw in ["crypto", "defi", "blockchain"]
            ):
                relevant.append(art)
        return relevant

    def get_headlines(self, articles: list[Article]) -> list[str]:
        return [art.title for art in articles if art.title]
