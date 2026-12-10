"""The market data service: the ONLY thing the rest of the app should import from src/data.

get_quote("AAPL") does:  validate -> cache -> primary source (with retries) -> backup source -> error
"""

import logging
import os
import re
from dataclasses import replace
from functools import lru_cache
from typing import Callable

from src.core.config import load_config
from src.data.errors import DataSourceUnavailable, InvalidTickerError
from src.data.models import Quote
from src.data.providers import fetch_alpha_vantage, fetch_yfinance
from src.utils.cache import TTLCache
from src.utils.retry import call_with_retry

logger = logging.getLogger("finance.market_data")

Provider = Callable[[str], Quote]

# Letters/digits plus . - = ^ (e.g. BRK-B, ^GSPC), max 10 chars. Rejects junk BEFORE any API call.
_SYMBOL_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=^]{0,9}$")


def normalize_symbol(raw: str) -> str:
    if not isinstance(raw, str):
        raise InvalidTickerError("Ticker symbol must be text.")
    symbol = raw.strip().upper()
    if not _SYMBOL_RE.match(symbol):
        raise InvalidTickerError(f"'{raw}' is not a valid ticker symbol format.")
    return symbol


class MarketDataService:
    def __init__(
        self,
        providers: list[tuple[str, Provider]],
        *,
        cache_ttl: float = 300,
        max_retries: int = 3,
        retry_base_delay: float = 0.5,
        clock=None,
        sleep=None,
    ):
        import time

        self._providers = providers
        self._retries = max_retries
        self._base_delay = retry_base_delay
        self._sleep = sleep or time.sleep
        self._cache = TTLCache(cache_ttl, clock=clock or time.monotonic)

    def get_quote(self, symbol: str) -> Quote:
        symbol = normalize_symbol(symbol)

        cached = self._cache.get(symbol)
        if cached is not None:
            return replace(cached, from_cache=True)

        failures: list[str] = []
        for name, fetch in self._providers:
            try:
                quote = call_with_retry(
                    lambda: fetch(symbol),
                    retries=self._retries,
                    base_delay=self._base_delay,
                    retry_on=(DataSourceUnavailable,),
                    sleep=self._sleep,
                )
            except InvalidTickerError:
                raise  # the ticker is wrong: no point asking another source
            except DataSourceUnavailable as exc:
                logger.warning("%s failed for %s: %s", name, symbol, exc)
                failures.append(f"{name}: {exc}")
                continue  # try the next (backup) source

            self._cache.set(symbol, quote)
            return quote

        raise DataSourceUnavailable("All market data sources failed: " + "; ".join(failures))


def build_default_service(config: dict | None = None) -> MarketDataService:
    """Wire the service from config.yaml and the .env keys."""
    cfg = (config or load_config())["market_data"]
    timeout = cfg["timeout_seconds"]

    available: dict[str, Provider] = {"yfinance": lambda s: fetch_yfinance(s, timeout)}
    key = os.environ.get("ALPHA_VANTAGE_API_KEY", "").strip()
    if key:  # the backup only exists if you gave it a key
        available["alpha_vantage"] = lambda s: fetch_alpha_vantage(s, key, timeout)

    order = [cfg["primary"], cfg["fallback"]]
    providers = [(name, available[name]) for name in order if name in available]

    return MarketDataService(
        providers,
        cache_ttl=cfg["cache_ttl_seconds"],
        max_retries=cfg["max_retries"],
        retry_base_delay=cfg.get("retry_base_delay_seconds", 0.5),
    )


@lru_cache(maxsize=1)
def get_default_service() -> MarketDataService:
    """One shared service (and so one shared cache) for the whole app."""
    return build_default_service()


def safe_get_quote(symbol: str, service: MarketDataService | None = None) -> dict:
    """The version agents will call. It NEVER raises: it returns a dict the LLM can read.

    Why: an exception inside an agent's tool call can crash the whole conversation. A clear
    {"ok": False, ...} lets the agent explain the problem to the user instead.
    """
    service = service or get_default_service()
    try:
        return {"ok": True, "quote": service.get_quote(symbol).to_dict()}
    except InvalidTickerError as exc:
        return {"ok": False, "error_type": "invalid_ticker", "message": str(exc)}
    except DataSourceUnavailable as exc:
        logger.error("Market data unavailable: %s", exc)
        return {
            "ok": False,
            "error_type": "data_unavailable",
            "message": "Live market data is temporarily unavailable. Please try again shortly.",
        }
