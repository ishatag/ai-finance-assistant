"""Company profiles: who the company is, how big it is, a few headline numbers, and its listed leaders.

Why live data and not articles: leaders and financial figures change. A fixed article would go stale
and state wrong names with confidence. This module fetches the facts when asked, caches them for a few
hours, says where they came from, and never raises into the UI or an agent.

Source: Yahoo Finance through the `yfinance` library (free, unofficial). It lists top officers but not
the full board of directors, and its figures can be delayed or imperfect. The profile says so.
"""

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from typing import Callable

from src.data.errors import DataSourceUnavailable, InvalidTickerError
from src.data.market_data import normalize_symbol
from src.utils.cache import TTLCache
from src.utils.retry import call_with_retry

logger = logging.getLogger("finance.company")

COMPANY_CACHE_TTL = 6 * 3600  # fundamentals change slowly; 6 hours
MAX_EXECUTIVES = 6
MAX_TEXT = 80

CAVEAT = ("Company details come from Yahoo Finance through a free library. Leaders listed may be out of date, the "
          "full board of directors is not included, and figures can be delayed. Confirm important facts on the "
          "company's investor-relations page or in its SEC filings (see the article on EDGAR).")

# Size groups on market capitalization, matching the knowledge-base article (the bands vary by source).
_SIZE_GROUPS = [(200e9, "Mega-cap"), (10e9, "Large-cap"), (2e9, "Mid-cap"), (250e6, "Small-cap"), (0, "Micro-cap")]


def _number(value, *, positive: bool = False) -> float | None:
    """A finite float, or None. Provider data is messy: strings, NaN, infinity, negatives."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or (positive and number <= 0):
        return None
    return number


def _text(value) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.split())
    return cleaned[:MAX_TEXT] or None


def format_money_short(amount: float | None) -> str:
    """12_345_678_901 -> '$12.35 billion'. Done in code so a model never has to scale numbers."""
    if amount is None:
        return "n/a"
    for size, word in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if abs(amount) >= size:
            return f"${amount / size:,.2f} {word}"
    return f"${amount:,.0f}"


@dataclass(frozen=True)
class CompanyProfile:
    symbol: str
    name: str
    quote_type: str = ""
    sector: str | None = None
    industry: str | None = None
    website: str | None = None
    employees: int | None = None
    market_cap: float | None = None
    trailing_pe: float | None = None
    forward_pe: float | None = None
    revenue: float | None = None
    profit_margin_pct: float | None = None
    week52_low: float | None = None
    week52_high: float | None = None
    currency: str = "USD"
    executives: tuple[tuple[str, str], ...] = ()  # (name, title)
    source: str = "yfinance"
    fetched_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def size_group(self) -> str | None:
        if self.market_cap is None:
            return None
        return next(label for floor, label in _SIZE_GROUPS if self.market_cap >= floor)

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol, "name": self.name, "quote_type": self.quote_type, "sector": self.sector,
            "industry": self.industry, "website": self.website, "employees": self.employees,
            "market_cap": self.market_cap, "market_cap_text": format_money_short(self.market_cap),
            "size_group": self.size_group, "trailing_pe": self.trailing_pe, "forward_pe": self.forward_pe,
            "revenue": self.revenue, "revenue_text": format_money_short(self.revenue),
            "profit_margin_pct": self.profit_margin_pct, "week52_low": self.week52_low,
            "week52_high": self.week52_high, "currency": self.currency,
            "executives": [{"name": n, "title": t} for n, t in self.executives],
            "source": self.source, "as_of": self.fetched_at.isoformat(timespec="seconds"),
        }


def profile_from_info(symbol: str, info: dict) -> CompanyProfile:
    """Turn the provider's raw dictionary into a CompanyProfile (a pure function, easy to test)."""
    if not isinstance(info, dict):
        info = {}
    name = _text(info.get("longName")) or _text(info.get("shortName"))
    if not name:
        raise InvalidTickerError(f"No company information found for '{symbol}'. Check the ticker symbol.")

    executives = []
    for officer in info.get("companyOfficers") or []:
        if not isinstance(officer, dict):
            continue
        person, title = _text(officer.get("name")), _text(officer.get("title"))
        if person and title:
            executives.append((person, title))
        if len(executives) >= MAX_EXECUTIVES:
            break

    margin = _number(info.get("profitMargins"))
    employees = _number(info.get("fullTimeEmployees"), positive=True)
    return CompanyProfile(
        symbol=symbol, name=name, quote_type=_text(info.get("quoteType")) or "",
        sector=_text(info.get("sector")), industry=_text(info.get("industry")), website=_text(info.get("website")),
        employees=None if employees is None else int(employees),
        market_cap=_number(info.get("marketCap"), positive=True),
        trailing_pe=_number(info.get("trailingPE"), positive=True),  # a loss-making company has no meaningful P/E
        forward_pe=_number(info.get("forwardPE"), positive=True),
        revenue=_number(info.get("totalRevenue"), positive=True),
        profit_margin_pct=None if margin is None else round(margin * 100, 1),
        week52_low=_number(info.get("fiftyTwoWeekLow"), positive=True),
        week52_high=_number(info.get("fiftyTwoWeekHigh"), positive=True),
        currency=_text(info.get("currency")) or "USD",
        executives=tuple(executives),
    )


def profile_facts(profile: dict) -> str:
    """Facts text for an LLM, from CompanyProfile.to_dict(). Every number is already formatted here."""
    lines = [f"Company: {profile['name']} ({profile['symbol']})."]
    if profile.get("sector") or profile.get("industry"):
        lines.append("Sector and industry: " + ", ".join(x for x in (profile.get("sector"), profile.get("industry")) if x) + ".")
    if profile.get("market_cap") is not None:
        lines.append(f"Market capitalization: {profile['market_cap_text']} ({profile['size_group']}).")
    if profile.get("revenue") is not None:
        lines.append(f"Revenue over the last twelve months: {profile['revenue_text']}.")
    if profile.get("profit_margin_pct") is not None:
        lines.append(f"Profit margin: {profile['profit_margin_pct']:.1f}%.")
    if profile.get("trailing_pe") is not None:
        lines.append(f"Trailing price-to-earnings ratio: {profile['trailing_pe']:.1f}.")
    elif profile.get("quote_type") == "EQUITY":
        lines.append("Trailing price-to-earnings ratio: not available (the company may not be profitable).")
    if profile.get("forward_pe") is not None:
        lines.append(f"Forward price-to-earnings ratio (analyst estimates): {profile['forward_pe']:.1f}.")
    if profile.get("week52_low") is not None and profile.get("week52_high") is not None:
        lines.append(f"52-week price range: {profile['week52_low']:,.2f} to {profile['week52_high']:,.2f} {profile['currency']}.")
    if profile.get("employees"):
        lines.append(f"Full-time employees: {profile['employees']:,}.")
    if profile.get("executives"):
        lines.append("Leaders listed by Yahoo Finance: " + "; ".join(
            f"{e['name']} ({e['title']})" for e in profile["executives"]) + ".")
    else:
        lines.append("No company leaders are listed for this symbol.")
    lines.append(f"Source: {profile['source']}, as of {profile['as_of']}. " + CAVEAT)
    return "\n".join(lines)


# ---------- provider ----------

def fetch_company_yfinance(symbol: str) -> CompanyProfile:
    try:
        import yfinance as yf

        info = yf.Ticker(symbol).info
    except Exception as exc:  # network errors, rate limits, library changes...
        raise DataSourceUnavailable(f"yfinance company request failed ({type(exc).__name__})") from exc
    return profile_from_info(symbol, info)


# ---------- service ----------

class CompanyService:
    def __init__(self, fetch: Callable[[str], CompanyProfile], *, cache_ttl: float = COMPANY_CACHE_TTL,
                 max_retries: int = 2, retry_base_delay: float = 0.5, clock=None, sleep=None):
        import time

        self._fetch = fetch
        self._retries = max_retries
        self._base_delay = retry_base_delay
        self._sleep = sleep or time.sleep
        self._cache = TTLCache(cache_ttl, clock=clock or time.monotonic)

    def get(self, symbol: str) -> CompanyProfile:
        symbol = normalize_symbol(symbol)
        cached = self._cache.get(symbol)
        if cached is not None:
            return cached
        profile = call_with_retry(lambda: self._fetch(symbol), retries=self._retries, base_delay=self._base_delay,
                                  retry_on=(DataSourceUnavailable,), sleep=self._sleep)
        self._cache.set(symbol, profile)
        return profile


@lru_cache(maxsize=1)
def get_default_company_service() -> CompanyService:
    from src.core.config import load_config

    cfg = load_config()["market_data"]
    return CompanyService(fetch_company_yfinance, max_retries=cfg["max_retries"],
                          retry_base_delay=cfg.get("retry_base_delay_seconds", 0.5))


def safe_get_company_profile(symbol: str, service: CompanyService | None = None) -> dict:
    """Never raises. {"ok": True, "profile": {...}} or {"ok": False, "error_type", "message"}."""
    try:
        service = service or get_default_company_service()
        return {"ok": True, "profile": service.get(symbol).to_dict()}
    except InvalidTickerError as exc:
        return {"ok": False, "error_type": "invalid_ticker", "message": str(exc)}
    except DataSourceUnavailable as exc:
        logger.error("Company data unavailable: %s", exc)
        return {"ok": False, "error_type": "data_unavailable",
                "message": "Company information is temporarily unavailable. Please try again shortly."}
    except Exception:  # noqa: BLE001  never let a provider quirk crash the screen or an agent
        logger.exception("Unexpected company profile error")
        return {"ok": False, "error_type": "error",
                "message": "Company information could not be loaded. Please try again."}
