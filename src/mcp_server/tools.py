"""The tools the MCP server offers. Plain Python functions: no MCP library needed to run or test them.

Why a separate file: the server (server.py) is only a thin layer that registers these functions.
All the real work already exists in earlier phases (market data, portfolio maths, goal calculators,
RAG search, news). These functions reuse it, so the MCP door gives exactly the same answers as the app.

Rules every tool follows (same as the rest of the project):
- It NEVER raises. Problems come back as {"ok": False, "message": ...} the calling AI can read.
- Messages never contain keys or raw exception text.
- Numbers come from Python code, never from a model.
- Results carry the education-not-advice disclaimer.
- Free-text questions pass through the same input guardrails as the chat app.
"""

import logging
from dataclasses import asdict
from typing import Callable

from src.core.guardrails import DISCLAIMER, NO_SOURCE_MESSAGE, check_input

logger = logging.getLogger(__name__)

MAX_PASSAGES = 8
MAX_HOLDINGS = 50
GENERIC_ERROR = "Something went wrong while running that tool. Please try again."


def _ok(**payload) -> dict:
    return {"ok": True, **payload, "disclaimer": DISCLAIMER}


def _fail(message: str, error_type: str = "error") -> dict:
    return {"ok": False, "error_type": error_type, "message": message, "disclaimer": DISCLAIMER}


# --- market data -------------------------------------------------------------------------------

def get_quote(symbol: str, quote_fn: Callable[[str], dict] | None = None) -> dict:
    """Latest price for one ticker (cached, with retry and a backup data source)."""
    try:
        if quote_fn is None:
            from src.web_app import services

            quote_fn = services.quote
        result = quote_fn(symbol)
    except Exception:  # noqa: BLE001 - tools must never raise
        logger.exception("get_quote failed")
        return _fail(GENERIC_ERROR)
    return {**result, "disclaimer": DISCLAIMER}


def get_price_history(symbol: str, period: str = "1mo",
                      history_fn: Callable[[str, str], dict] | None = None) -> dict:
    """Daily closing prices for one ticker over a period such as 5d, 1mo, 6mo, 1y."""
    try:
        if history_fn is None:
            from src.web_app import services

            history_fn = services.history
        result = history_fn(symbol, period)
    except Exception:  # noqa: BLE001
        logger.exception("get_price_history failed")
        return _fail(GENERIC_ERROR)
    return {**result, "disclaimer": DISCLAIMER}


def get_company_profile(symbol: str, profile_fn: Callable[[str], dict] | None = None) -> dict:
    """Company facts: sector, market cap, revenue, margin, P/E and listed leaders (live, cached, with caveats)."""
    try:
        if profile_fn is None:
            from src.web_app import services

            profile_fn = services.company
        result = profile_fn(symbol)
    except Exception:  # noqa: BLE001
        logger.exception("get_company_profile failed")
        return _fail(GENERIC_ERROR)
    if result.get("ok"):
        from src.data.company import CAVEAT

        result = {**result, "caveat": CAVEAT}
    return {**result, "disclaimer": DISCLAIMER}


# --- portfolio ---------------------------------------------------------------------------------

def analyze_portfolio(holdings: list[dict], quote_fn: Callable[[str], dict] | None = None) -> dict:
    """Value, weights, gains and concentration for holdings like
    [{"symbol": "AAPL", "shares": 10, "cost_basis_per_share": 150}]. Prices are fetched live."""
    from src.core.portfolio import PortfolioError, analyze_portfolio as run_analysis, parse_holdings

    if not isinstance(holdings, list) or not holdings:
        return _fail("Give at least one holding, for example "
                     '[{"symbol": "AAPL", "shares": 10}].', "invalid_input")
    if len(holdings) > MAX_HOLDINGS:
        return _fail(f"Please send at most {MAX_HOLDINGS} holdings at a time.", "invalid_input")
    try:
        parsed = parse_holdings(holdings)
    except PortfolioError as exc:
        return _fail(str(exc), "invalid_input")
    except Exception:  # noqa: BLE001 - e.g. rows that are not dictionaries
        return _fail("Each holding needs a symbol and a number of shares.", "invalid_input")

    try:
        if quote_fn is None:
            from src.web_app import services

            quote_fn = services.quote
        prices, price_notes = {}, []
        for holding in parsed:
            result = quote_fn(holding.symbol)
            if result.get("ok"):
                prices[holding.symbol] = result["quote"]["price"]
            else:
                price_notes.append(f"{holding.symbol}: {result.get('message', 'no price')}")
        analysis = run_analysis(parsed, prices)
    except PortfolioError as exc:
        return _fail(str(exc), "analysis_failed")
    except Exception:  # noqa: BLE001
        logger.exception("analyze_portfolio failed")
        return _fail(GENERIC_ERROR)

    return _ok(
        summary=analysis.to_facts_text(),
        total_value=round(analysis.total_value, 2),
        largest_holding_pct=round(analysis.top_weight_pct, 1),
        top3_pct=round(analysis.top3_weight_pct, 1),
        effective_holdings=round(analysis.effective_holdings, 1),
        flags=analysis.flags,
        unpriced=analysis.unpriced,
        positions=[asdict(p) for p in analysis.positions],
        price_notes=price_notes,
    )


# --- goal planning -----------------------------------------------------------------------------

def plan_goal(target_amount: float | None = None, current_savings: float | None = None,
              monthly_contribution: float | None = None, years: float | None = None,
              annual_return_pct: float | None = None, risk_appetite: str | None = None,
              scenario_rates: list[float] | None = None) -> dict:
    """Compound-growth projections. Give at least two of: target_amount, years, monthly_contribution.
    Optional risk_appetite ("conservative", "moderate" or "aggressive") picks an illustrative return plus a
    lower case. With no annual_return_pct and no risk_appetite, three example rates are shown
    (illustrations, not predictions)."""
    from src.agents.goal_planning import NEEDS_MORE, GoalInputs, build_goal_facts
    from src.core.calculators import CalculationError

    try:
        if scenario_rates is None:
            from src.core.config import load_config

            scenario_rates = load_config().get("goal_planning", {}).get("scenario_rates_pct", [3, 5, 7])
        inputs = GoalInputs(target_amount=target_amount, current_savings=current_savings,
                            monthly_contribution=monthly_contribution, years=years,
                            annual_return_pct=annual_return_pct, risk_appetite=risk_appetite)
        facts = build_goal_facts(inputs, list(scenario_rates))
    except CalculationError as exc:
        return _fail(str(exc), "invalid_input")
    except Exception:  # noqa: BLE001
        logger.exception("plan_goal failed")
        return _fail(GENERIC_ERROR)
    if facts is None:
        return _fail(NEEDS_MORE, "needs_more_input")
    return _ok(summary=facts)


# --- knowledge base (RAG) ----------------------------------------------------------------------

def search_knowledge(question: str, categories: list[str] | None = None, max_results: int = 4,
                     knowledge_base=None) -> dict:
    """Search the 75 finance-education articles. Returns passages with their source links."""
    check = check_input(question or "")
    if not check.allowed:
        return _fail(check.message, "blocked_by_guardrail")
    max_results = max(1, min(int(max_results or 4), MAX_PASSAGES))
    try:
        if knowledge_base is None:
            from src.rag.factory import get_knowledge_base

            knowledge_base = get_knowledge_base()
        hits = knowledge_base.search(question, k=max_results, categories=categories or None)
    except ValueError as exc:  # empty question or unknown category: the message is user-friendly
        return _fail(str(exc), "invalid_input")
    except Exception:  # noqa: BLE001
        logger.exception("search_knowledge failed")
        return _fail("The knowledge base is not available. Build it first with: python -m src.rag.build_index",
                     "knowledge_base_unavailable")

    if not hits:
        return _ok(passages=[], message=NO_SOURCE_MESSAGE)
    passages = [{
        "text": hit.text, "score": round(hit.score, 3), "title": hit.title, "category": hit.category,
        "source_name": hit.source_name, "source_url": hit.source_url, "citation": hit.citation,
    } for hit in hits]
    extra = {"notice": check.notice} if check.notice else {}
    return _ok(passages=passages, **extra)


def list_categories(categories: list[str] | None = None) -> dict:
    """The topic categories the knowledge base is organised into (usable as search filters)."""
    try:
        if categories is None:
            from src.core.config import load_config

            categories = load_config()["rag"]["categories"]
    except Exception:  # noqa: BLE001
        return _fail(GENERIC_ERROR)
    return _ok(categories=list(categories))


# --- news --------------------------------------------------------------------------------------

def get_news(query: str, news_client=None) -> dict:
    """Recent news headlines (Tavily) with links. Needs TAVILY_API_KEY in .env."""
    from src.data.news import NewsUnavailable, build_news_client

    check = check_input(query or "")
    if not check.allowed:
        return _fail(check.message, "blocked_by_guardrail")
    if not (query or "").strip():
        return _fail("Please say what news topic to look up.", "invalid_input")
    try:
        client = news_client if news_client is not None else build_news_client()
        if client is None:
            return _fail("News search is not set up (no TAVILY_API_KEY in .env).", "not_configured")
        items = client.search(query)
    except NewsUnavailable as exc:
        return _fail(str(exc), "data_unavailable")
    except Exception:  # noqa: BLE001
        logger.exception("get_news failed")
        return _fail(GENERIC_ERROR)
    return _ok(items=[{"title": i.title, "url": i.url, "snippet": i.snippet,
                       "published": i.published, "source": i.domain} for i in items])
