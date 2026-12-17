"""Everything the screens need, prepared as plain data. NO Streamlit or Plotly in this file.

Why separate it? Streamlit code is hard to unit-test because it draws on a screen. If the logic
(what to show, how to format, what to do with bad input) lives here instead, it is ordinary Python
we can test fast, and the Streamlit files only place the results on the page.
"""

import csv
import io
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

from src.core.guardrails import redact_sensitive
from src.core.portfolio import (Holding, PortfolioAnalysis, PortfolioError, analyze_portfolio,
                                parse_holdings)
from src.workflow.synthesizer import FinalAnswer

INDEXES = [("S&P 500", "^GSPC"), ("Dow Jones", "^DJI"), ("Nasdaq Composite", "^IXIC")]
DEFAULT_WATCHLIST = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
MAX_WATCHLIST = 8

EXAMPLE_QUESTIONS = [
    "What is an ETF?",
    "How are capital gains taxed?",
    "I want $50,000 in 10 years, have $5,000 saved and prefer moderate risk. How much per month?",
    "How is Apple stock doing today?",
    "Latest news about Microsoft",
    "Explain my portfolio",
]

HOLDING_COLUMNS = ["symbol", "shares", "cost_basis_per_share"]


# ---------------------------------------------------------------- text safety

def escape_dollars(text: str) -> str:
    """Streamlit renders $...$ as a math formula, which garbles '$5,000 ... $50,000'. Escape it."""
    return text.replace("$", r"\$")


# ---------------------------------------------------------------- chat display

def answer_to_view(final: FinalAnswer) -> dict:
    """A FinalAnswer as display data: labelled sections, each with text and links."""
    multi = len(final.sections) > 1
    sections = []
    for s in final.sections:
        sections.append({
            "label": s["label"] if multi else "",
            "text": escape_dollars(s["text"]),
            "status": s["status"],
            "sources": [{"title": src["title"], "name": src["source_name"],
                         "url": None if src["source_url"].lower() == "n/a" else src["source_url"]}
                        for src in s["sources"]],
        })
    return {
        "routed_to": [s["label"] for s in final.sections if s["label"]],
        "sections": sections,
        "disclaimer": final.disclaimer,
        "grounded": final.grounded,
    }


def error_view(message: str) -> dict:
    return {"routed_to": [], "sections": [{"label": "", "text": escape_dollars(message), "status": "error", "sources": []}],
            "disclaimer": "", "grounded": False}


def plain_text(view: dict) -> str:
    """The answer as plain text, used as 'assistant' history for the router on the next turn."""
    return "\n\n".join(s["text"].replace("\\$", "$") for s in view["sections"])


def history_for_assistant(messages: list[dict], max_messages: int = 12) -> list[dict]:
    """Turn the on-screen messages into the [{"role","content"}] list the router expects."""
    out = []
    for m in messages[-max_messages:]:
        if m["role"] == "user":
            out.append({"role": "user", "content": redact_sensitive(m["content"])})
        else:
            out.append({"role": "assistant", "content": m.get("plain", "")})
    return out


def fetch_quotes(symbols: list[str], quote_fn: Callable[[str], dict]) -> list[dict]:
    """Look up several symbols at once (network calls mostly wait), keeping the original order."""
    if not symbols:
        return []
    with ThreadPoolExecutor(max_workers=min(4, len(symbols))) as pool:
        return list(pool.map(quote_fn, symbols))


# ---------------------------------------------------------------- portfolio tab

def _clean(value):
    """Blank cells arrive as None, NaN or ''. Normalise them all to None."""
    if value is None or type(value).__name__ == "NAType":  # pandas' own "missing" marker
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return value


def holdings_from_rows(rows: list[dict]) -> list[Holding]:
    """Rows from the editable table -> validated Holdings. Fully blank rows are ignored."""
    cleaned = []
    for row in rows:
        symbol, shares, cost = (_clean(row.get(k)) for k in HOLDING_COLUMNS)
        if symbol is None and shares is None and cost is None:
            continue
        cleaned.append({"symbol": symbol or "", "shares": shares, "cost_basis_per_share": cost})
    if not cleaned:
        raise PortfolioError("Add at least one holding (symbol and number of shares).")
    return parse_holdings(cleaned)


def holdings_from_upload(filename: str, data: bytes) -> list[Holding]:
    """An uploaded .csv or .json file -> Holdings."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise PortfolioError("The file must be plain text (UTF-8).") from None
    try:
        rows = list(csv.DictReader(io.StringIO(text))) if filename.lower().endswith(".csv") else json.loads(text)
    except ValueError as exc:
        raise PortfolioError(f"Could not read {filename}: {exc}") from None
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        raise PortfolioError("The file must contain a non-empty list of holdings with symbol and shares.")
    return holdings_from_rows(rows)


def holdings_to_rows(holdings: list[Holding]) -> list[dict]:
    return [{"symbol": h.symbol, "shares": h.shares, "cost_basis_per_share": h.cost_basis_per_share} for h in holdings]


@dataclass
class Dashboard:
    analysis: PortfolioAnalysis
    metrics: list[dict]  # [{"label", "value", "delta"|None}] for the KPI row
    table: list[dict]
    allocation: list[tuple[str, float]]  # (symbol, weight %) largest first
    gain_loss: list[tuple[str, float]]  # (symbol, $) only holdings with a cost basis
    flags: list[str]
    unpriced: list[str]
    sources: list[str] = field(default_factory=list)


def _money(x: float) -> str:
    return f"-${abs(x):,.2f}" if x < 0 else f"${x:,.2f}"


def build_dashboard(holdings: list[Holding], quote_fn: Callable[[str], dict]) -> Dashboard:
    """Fetch prices, analyse, and shape the result for the screen. Raises PortfolioError if nothing can be priced."""
    prices, sources = {}, []
    for h, result in zip(holdings, fetch_quotes([h.symbol for h in holdings], quote_fn)):
        if result["ok"]:
            prices[h.symbol] = result["quote"]["price"]
            sources.append(f"{h.symbol} via {result['quote']['source']}")
    analysis = analyze_portfolio(holdings, prices)

    metrics = [
        {"label": "Total value", "value": _money(analysis.total_value), "delta": None},
        {"label": "Largest holding", "value": f"{analysis.top_weight_pct:.1f}%", "delta": None},
        {"label": "Effective holdings", "value": f"{analysis.effective_holdings:.1f}", "delta": None},
    ]
    if analysis.total_gain_loss is not None:
        pct = f"{analysis.total_gain_loss_pct:+.1f}%" if analysis.total_gain_loss_pct is not None else None
        metrics.insert(1, {"label": "Gain / loss vs cost", "value": _money(analysis.total_gain_loss), "delta": pct})

    table = [{
        "Symbol": p.symbol, "Shares": p.shares, "Price": round(p.price, 2), "Value": round(p.value, 2),
        "Weight %": round(p.weight_pct, 1),
        "Gain/loss $": None if p.gain_loss is None else round(p.gain_loss, 2),
        "Gain/loss %": None if p.gain_loss_pct is None else round(p.gain_loss_pct, 1),
    } for p in analysis.positions]

    return Dashboard(
        analysis=analysis, metrics=metrics, table=table,
        allocation=[(p.symbol, round(p.weight_pct, 1)) for p in analysis.positions],
        gain_loss=[(p.symbol, round(p.gain_loss, 2)) for p in analysis.positions if p.gain_loss is not None],
        flags=[escape_dollars(f) for f in analysis.flags], unpriced=analysis.unpriced, sources=sources,
    )


# ---------------------------------------------------------------- market tab

def parse_watchlist(text: str) -> list[str]:
    """'aapl, msft  nvda' -> ['AAPL', 'MSFT', 'NVDA'] (unique, capped)."""
    symbols = [s.strip().upper() for s in re.split(r"[,\s;]+", text or "") if s.strip()]
    return list(dict.fromkeys(symbols))[:MAX_WATCHLIST]


def build_market_rows(symbols: list[tuple[str, str]], quote_fn: Callable[[str], dict]) -> list[dict]:
    """symbols = [(display name, ticker)]. One row per symbol; a failure becomes a row, not an exception."""
    rows = []
    for (name, symbol), result in zip(symbols, fetch_quotes([sym for _, sym in symbols], quote_fn)):
        if result["ok"]:
            q = result["quote"]
            rows.append({"name": name, "symbol": q["symbol"], "ok": True, "price": q["price"], "change": q["change"],
                         "change_pct": q["change_pct"], "currency": q["currency"], "source": q["source"],
                         "as_of": q["as_of"], "message": ""})
        else:
            rows.append({"name": name, "symbol": symbol, "ok": False, "price": None, "change": None,
                         "change_pct": None, "currency": "", "source": "", "as_of": "", "message": result["message"]})
    return rows


def market_table(rows: list[dict]) -> list[dict]:
    return [{
        "Name": r["name"], "Symbol": r["symbol"],
        "Price": r["price"] if r["ok"] else None,
        "Change": r["change"], "Change %": r["change_pct"],
        "Status": "OK" if r["ok"] else r["message"],
    } for r in rows]


def change_series(rows: list[dict]) -> list[tuple[str, float]]:
    """(label, change %) for rows that have a change, for the bar chart."""
    return [(r["symbol"], r["change_pct"]) for r in rows if r["ok"] and r["change_pct"] is not None]


# ---------------------------------------------------------------- company profile

def _na(value, template: str = "{}") -> str:
    return "n/a" if value is None else template.format(value)


def profile_view(result: dict) -> dict:
    """Shape a safe_get_company_profile() result for the screen. No Streamlit here, so it is easy to test."""
    from src.data.company import CAVEAT

    if not result.get("ok"):
        return {"ok": False, "message": result.get("message") or "Company information is unavailable."}
    p = result["profile"]
    website = p.get("website") or ""
    low, high = p.get("week52_low"), p.get("week52_high")
    metrics = [
        ("Market cap", p["market_cap_text"] if p.get("market_cap") is not None else "n/a"),
        ("Size group", _na(p.get("size_group"))),
        ("Revenue (12 months)", p["revenue_text"] if p.get("revenue") is not None else "n/a"),
        ("Profit margin", _na(p.get("profit_margin_pct"), "{:.1f}%")),
        ("P/E (trailing)", _na(p.get("trailing_pe"), "{:.1f}")),
        ("P/E (forward)", _na(p.get("forward_pe"), "{:.1f}")),
        ("52-week range", "n/a" if low is None or high is None else f"{low:,.2f} to {high:,.2f}"),
        ("Employees", _na(p.get("employees"), "{:,}")),
    ]
    subtitle = " | ".join(x for x in (p.get("sector"), p.get("industry")) if x) or (p.get("quote_type") or "")
    return {
        "ok": True,
        "title": f"{p['name']} ({p['symbol']})",
        "subtitle": subtitle,
        "metrics": metrics,
        "executives": [{"Name": e["name"], "Title": e["title"]} for e in p.get("executives", [])],
        "website": website if website.lower().startswith(("http://", "https://")) else None,
        "caption": f"Source: {p['source']}, as of {p['as_of'][:10]}. " + CAVEAT,
    }


# ---------------------------------------------------------------- sidebar

def setup_status(env: dict | None = None) -> list[dict]:
    """Which keys are configured. Never shows a key, only whether it exists."""
    env = os.environ if env is None else env

    def has(name: str) -> bool:
        value = str(env.get(name, "")).strip()
        return bool(value) and not value.startswith("your-")

    return [
        {"label": "OpenAI key (needed for chat)", "ok": has("OPENAI_API_KEY"), "hint": "Add OPENAI_API_KEY to .env"},
        {"label": "Tavily key (news)", "ok": has("TAVILY_API_KEY"), "hint": "Optional. Add TAVILY_API_KEY to .env"},
        {"label": "Alpha Vantage key (backup prices)", "ok": has("ALPHA_VANTAGE_API_KEY"), "hint": "Optional backup source"},
    ]
