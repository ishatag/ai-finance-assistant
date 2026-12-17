"""News search through the Tavily API, with a cache and polite failure handling.

Like market data, news is an outside service that can be down, slow, out of credits or missing
its key. Everything here turns those problems into ONE exception (NewsUnavailable) with a message
that is safe to show: it never contains the API key.

The free Tavily plan has a small monthly credit budget, so identical searches are cached for a
while (default 15 minutes) instead of being paid for again.
"""

import logging
import os
import re
from dataclasses import dataclass
from urllib.parse import urlparse

import requests

from src.utils.cache import TTLCache
from src.utils.retry import call_with_retry

logger = logging.getLogger("finance.news")

TAVILY_URL = "https://api.tavily.com/search"


class NewsUnavailable(Exception):
    """News could not be fetched. str(exc) is safe to show to the user."""


class _Transient(Exception):
    """Internal: a failure worth retrying (timeout, 5xx, 429)."""


@dataclass(frozen=True)
class NewsItem:
    title: str
    url: str
    snippet: str
    published: str  # as given by the API, may be ""

    @property
    def domain(self) -> str:
        return urlparse(self.url).netloc.removeprefix("www.") or "unknown source"


def _time_range(days: int) -> str:
    return "day" if days <= 1 else "week" if days <= 7 else "month" if days <= 31 else "year"


def clean_title(text: str) -> str:
    """Remove stray web-page markup (such as HTML comments) that some sites leave in their titles."""
    text = re.sub(r"<!--.*?-->", "", text or "")
    return re.sub(r"\s+", " ", text).strip()


def parse_results(payload: dict, max_results: int) -> list[NewsItem]:
    """Interpret Tavily's JSON (a pure function, easy to test). Skips entries without a URL."""
    items = []
    for raw in (payload or {}).get("results") or []:
        url = str(raw.get("url") or "").strip()
        if not url:
            continue
        items.append(NewsItem(
            title=clean_title(str(raw.get("title") or "")) or "Untitled",
            url=url,
            snippet=str(raw.get("content") or "").strip(),
            published=str(raw.get("published_date") or "").strip(),
        ))
    return items[:max_results]


class TavilyNewsClient:
    def __init__(self, api_key: str, *, topic: str = "news", max_results: int = 5, days: int = 7,
                 timeout: float = 10.0, cache_ttl: float = 900, max_retries: int = 2,
                 retry_base_delay: float = 0.5, http_post=None, clock=None, sleep=None):
        import time

        self._key = api_key
        self._topic, self._max, self._days = topic, max_results, days
        self._timeout, self._retries, self._delay = timeout, max_retries, retry_base_delay
        self._post = http_post or requests.post  # injectable so tests never touch the network
        self._sleep = sleep or time.sleep
        self._cache = TTLCache(cache_ttl, clock=clock or time.monotonic)

    def search(self, query: str) -> list[NewsItem]:
        query = (query or "").strip()
        if not query:
            raise NewsUnavailable("There was nothing to search for.")

        cache_key = f"{self._topic}|{self._days}|{query.lower()}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        try:
            payload = call_with_retry(lambda: self._request(query), retries=self._retries,
                                      base_delay=self._delay, retry_on=(_Transient,), sleep=self._sleep)
        except _Transient:
            raise NewsUnavailable("The news service is not responding right now.") from None

        items = parse_results(payload, self._max)
        self._cache.set(cache_key, items)
        return items

    def _request(self, query: str) -> dict:
        body = {"query": query, "topic": self._topic, "max_results": self._max,
                "time_range": _time_range(self._days), "search_depth": "basic", "include_answer": False}
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        try:
            response = self._post(TAVILY_URL, json=body, headers=headers, timeout=self._timeout)
        except requests.RequestException as exc:
            logger.warning("Tavily request failed (%s)", type(exc).__name__)
            raise _Transient() from None

        status = response.status_code
        if status == 200:
            try:
                return response.json()
            except ValueError:
                raise NewsUnavailable("The news service sent an unreadable reply.") from None
        logger.warning("Tavily returned HTTP %s", status)
        if status in (401, 403):
            raise NewsUnavailable("The news service rejected the API key. Check TAVILY_API_KEY in your .env file.")
        if status in (429, 432, 433):
            raise NewsUnavailable("The news search limit has been reached for now.")
        if status >= 500:
            raise _Transient()
        raise NewsUnavailable("The news service could not handle that search.")


def build_news_client(config: dict | None = None) -> TavilyNewsClient | None:
    """Returns None when no key is configured, so the agent can say 'news is not set up'."""
    from src.core.config import load_config

    cfg = (config or load_config()).get("news", {})
    key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not key or key.startswith("your-"):
        return None
    return TavilyNewsClient(
        key, topic=cfg.get("topic", "news"), max_results=cfg.get("max_results", 5), days=cfg.get("days", 7),
        timeout=cfg.get("timeout_seconds", 10), cache_ttl=cfg.get("cache_ttl_seconds", 900),
        max_retries=cfg.get("max_retries", 2),
    )
