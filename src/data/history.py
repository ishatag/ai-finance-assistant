"""Daily closing prices for the Market overview chart.

Same safety pattern as quotes (Phase 1): validate the symbol, cache, retry transient failures, and
offer a safe_ version that never raises. Only yfinance is used here; if it is down the chart simply
says history is unavailable (quotes can still work through the Alpha Vantage backup).
"""

import logging
import math
from functools import lru_cache
from typing import Callable

from src.core.config import load_config
from src.data.errors import DataSourceUnavailable, InvalidTickerError
from src.data.market_data import normalize_symbol
from src.utils.cache import TTLCache
from src.utils.retry import call_with_retry

logger = logging.getLogger("finance.history")

VALID_PERIODS = ("5d", "1mo", "3mo", "6mo", "1y")

HistoryFetch = Callable[[str, str], list[dict]]


def history_from_series(symbol: str, dates: list[str], closes: list[float]) -> list[dict]:
    """Pair dates with closes, dropping missing values (a pure function, easy to test)."""
    points = [{"date": d, "close": round(float(c), 2)}
              for d, c in zip(dates, closes) if c is not None and not math.isnan(float(c))]
    if not points:
        raise InvalidTickerError(f"No price history found for '{symbol}'. Check the ticker symbol.")
    return points


def fetch_history_yfinance(symbol: str, period: str, timeout: float = 10.0) -> list[dict]:
    try:
        import yfinance as yf

        frame = yf.Ticker(symbol).history(period=period, timeout=timeout)
    except Exception as exc:  # network errors, rate limits, library changes...
        raise DataSourceUnavailable(f"yfinance history request failed ({type(exc).__name__})") from exc

    if frame is None or frame.empty:
        raise InvalidTickerError(f"No price history found for '{symbol}'. Check the ticker symbol.")
    dates = [d.strftime("%Y-%m-%d") for d in frame.index]
    return history_from_series(symbol, dates, frame["Close"].tolist())


class HistoryService:
    def __init__(self, fetch: HistoryFetch, *, cache_ttl: float = 900, max_retries: int = 2,
                 retry_base_delay: float = 0.5, clock=None, sleep=None):
        import time

        self._fetch = fetch
        self._retries, self._delay = max_retries, retry_base_delay
        self._sleep = sleep or time.sleep
        self._cache = TTLCache(cache_ttl, clock=clock or time.monotonic)

    def get(self, symbol: str, period: str = "1mo") -> list[dict]:
        symbol = normalize_symbol(symbol)
        if period not in VALID_PERIODS:
            raise InvalidTickerError(f"Period must be one of: {', '.join(VALID_PERIODS)}.")
        key = f"{symbol}|{period}"
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        points = call_with_retry(lambda: self._fetch(symbol, period), retries=self._retries,
                                 base_delay=self._delay, retry_on=(DataSourceUnavailable,), sleep=self._sleep)
        self._cache.set(key, points)
        return points


@lru_cache(maxsize=1)
def get_default_history_service() -> HistoryService:
    cfg = load_config()["market_data"]
    timeout = cfg["timeout_seconds"]
    return HistoryService(lambda s, p: fetch_history_yfinance(s, p, timeout),
                          max_retries=cfg["max_retries"], retry_base_delay=cfg.get("retry_base_delay_seconds", 0.5))


def safe_get_history(symbol: str, period: str = "1mo", service: HistoryService | None = None) -> dict:
    """Never raises. {"ok": True, "points": [{"date", "close"}...]} or {"ok": False, "message": ...}."""
    try:
        service = service or get_default_history_service()
        return {"ok": True, "points": service.get(symbol, period)}
    except InvalidTickerError as exc:
        return {"ok": False, "error_type": "invalid_ticker", "message": str(exc)}
    except DataSourceUnavailable as exc:
        logger.error("History unavailable: %s", exc)
        return {"ok": False, "error_type": "data_unavailable",
                "message": "Price history is temporarily unavailable. Please try again shortly."}
