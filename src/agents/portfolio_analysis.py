"""Portfolio Analysis agent: explains the user's own holdings (value, weights, gains, concentration).

The holdings come from a PortfolioStore (filled by the chat tool now, by the Portfolio tab later).
Prices come from the Phase 1 market data service; every number is computed in Python.
"""

from typing import Callable

from src.agents.base import AgentAnswer, data_source, explain_facts
from src.core.portfolio import PortfolioError, PortfolioStore, analyze_portfolio

NO_PORTFOLIO = ("I don't have your portfolio yet. Add your holdings first (symbol, number of shares, and optionally "
                "what you paid per share), then ask again. In the chat tool, start it with --portfolio <file>.")

ROLE = ("You explain a portfolio analysis to a beginner. Point out what stands out about concentration, "
        "diversification and gains or losses, using the teaching thresholds exactly as described, and say they "
        "are simple rules for learning. Frame ideas as things to think about, never as instructions to trade or "
        "rebalance to a target.")


class PortfolioAnalysisAgent:
    def __init__(self, store: PortfolioStore, llm, quote_fn: Callable[[str], dict]):
        self._store = store
        self._llm = llm
        self._quote = quote_fn

    def answer(self, query: str) -> AgentAnswer:
        holdings = self._store.get()
        if not holdings:
            return AgentAnswer(text=NO_PORTFOLIO)

        prices, sources = {}, []
        for h in holdings:
            result = self._quote(h.symbol)
            if result["ok"]:
                q = result["quote"]
                prices[h.symbol] = q["price"]
                url = f"https://finance.yahoo.com/quote/{q['symbol']}" if q["source"] == "yfinance" else "n/a"
                sources.append(data_source(f"{q['symbol']} quote", q["source"], url, "market_data"))

        try:
            analysis = analyze_portfolio(holdings, prices)
        except PortfolioError as exc:
            return AgentAnswer(text=f"I couldn't analyse your portfolio: {exc}")

        facts = analysis.to_facts_text()
        text = explain_facts(self._llm, ROLE, query, facts, fallback=facts)
        return AgentAnswer(text=text, sources=sources, grounded=True)
