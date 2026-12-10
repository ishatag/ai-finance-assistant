"""One function per data source. Each returns a Quote or raises one of our two errors.

Keeping providers small and separate means the service layer can swap or add sources
without changing anything else.
"""

import math

from src.data.errors import DataSourceUnavailable, InvalidTickerError
from src.data.models import Quote

ALPHA_VANTAGE_URL = "https://www.alphavantage.co/query"


# ---------- yfinance (primary, no API key) ----------

def quote_from_closes(symbol: str, closes: list[float], currency: str, source: str) -> Quote:
    """Turn a list of daily closing prices into a Quote (pure function: easy to test)."""
    clean = [float(c) for c in closes if c is not None and not math.isnan(c)]
    if not clean:
        raise InvalidTickerError(f"No price data found for '{symbol}'. Check the ticker symbol.")
    price = clean[-1]
    previous = clean[-2] if len(clean) > 1 else None
    return Quote(symbol=symbol, price=price, previous_close=previous, currency=currency, source=source)


def fetch_yfinance(symbol: str, timeout: float = 10.0) -> Quote:
    try:
        import yfinance as yf

        ticker = yf.Ticker(symbol)
        history = ticker.history(period="5d", timeout=timeout)
    except Exception as exc:  # network errors, rate limits, library changes...
        raise DataSourceUnavailable(f"yfinance request failed ({type(exc).__name__})") from exc

    closes = [] if history is None or history.empty else history["Close"].tolist()
    return quote_from_closes(symbol, closes, _yfinance_currency(ticker), "yfinance")


def _yfinance_currency(ticker) -> str:
    try:
        return str(ticker.fast_info["currency"])
    except Exception:
        return "USD"  # a missing currency label should never fail the whole quote


# ---------- Alpha Vantage (fallback, needs a free API key) ----------

def parse_alpha_vantage(symbol: str, payload: dict) -> Quote:
    """Interpret Alpha Vantage's JSON (pure function: easy to test)."""
    # Rate-limit and quota messages arrive as normal-looking JSON with a "Note" or "Information" key.
    if "Note" in payload or "Information" in payload:
        raise DataSourceUnavailable("Alpha Vantage rate limit or quota reached")
    if "Error Message" in payload:
        raise InvalidTickerError(f"Alpha Vantage does not recognise '{symbol}'")

    data = payload.get("Global Quote") or {}
    raw_price = data.get("05. price")
    if not raw_price:
        raise InvalidTickerError(f"No price data found for '{symbol}'. Check the ticker symbol.")

    raw_prev = data.get("08. previous close")
    return Quote(
        symbol=symbol,
        price=float(raw_price),
        previous_close=float(raw_prev) if raw_prev else None,
        currency="USD",
        source="alpha_vantage",
    )


def fetch_alpha_vantage(symbol: str, api_key: str, timeout: float = 10.0) -> Quote:
    try:
        import requests

        response = requests.get(
            ALPHA_VANTAGE_URL,
            params={"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": api_key},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        # Only the exception TYPE goes in the message: the full text can contain the URL, and
        # the URL contains your API key.
        raise DataSourceUnavailable(f"Alpha Vantage request failed ({type(exc).__name__})") from exc
    return parse_alpha_vantage(symbol, payload)
