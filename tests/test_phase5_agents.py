from types import SimpleNamespace

import pytest

from src.agents.base import AgentAnswer, explain_facts, pick_cited
from src.agents.goal_planning import (NEEDS_MORE, GoalInputs, GoalPlanningAgent, LLMGoalExtractor,
                                      build_goal_facts)
from src.agents.market_analysis import (NEEDS_TICKER, LLMTickerExtractor, MarketAnalysisAgent,
                                        tickers_from_text)
from src.agents.news_synthesizer import NOT_CONFIGURED, NO_RESULTS, NewsSynthesizerAgent
from src.agents.portfolio_analysis import NO_PORTFOLIO, PortfolioAnalysisAgent
from src.core.calculators import required_monthly_contribution
from src.core.portfolio import Holding, PortfolioStore
from src.data.news import NewsItem, NewsUnavailable
from src.workflow.agents import build_agents, make_agent_fn
from src.workflow.state import AGENTS


class FakeLLM:
    def __init__(self, reply="A friendly explanation."):
        self.reply, self.calls = reply, []

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=self.reply)


class BrokenLLM:
    def invoke(self, messages):
        raise RuntimeError("401 sk-SECRET")


def system_text(llm):
    return llm.calls[0][0].content


# ---------------- shared helpers ----------------

def test_explain_facts_returns_fallback_on_failure_or_empty_reply():
    assert explain_facts(BrokenLLM(), "role", "q", "facts", fallback="FALLBACK") == "FALLBACK"
    assert explain_facts(FakeLLM("   "), "role", "q", "facts", fallback="FALLBACK") == "FALLBACK"


def test_explain_facts_puts_rules_and_facts_in_the_prompt():
    llm = FakeLLM()
    explain_facts(llm, "ROLE TEXT", "my question", "THE FACTS", fallback="x")
    system, human = llm.calls[0]
    assert "ROLE TEXT" in system.content and "THE FACTS" in system.content and "Use ONLY the FACTS" in system.content
    assert human.content == "my question"


def test_pick_cited():
    sources = [{"title": "a"}, {"title": "b"}, {"title": "c"}]
    assert pick_cited("claim [2]", sources) == [{"title": "b"}]
    assert pick_cited("no markers", sources) == sources
    assert pick_cited("bad [9]", sources) == sources


# ---------------- goal planning ----------------

class FixedExtractor:
    def __init__(self, value):
        self.value = value

    def extract(self, query):
        return self.value


def goal_agent(inputs, llm=None):
    llm = llm or FakeLLM()
    return GoalPlanningAgent(FixedExtractor(inputs), llm), llm


def test_goal_required_monthly_uses_the_given_rate():
    agent, llm = goal_agent(GoalInputs(target_amount=50_000, current_savings=5_000, years=10, annual_return_pct=5))
    result = agent.answer("retire")
    expected = required_monthly_contribution(50_000, 5_000, 5, 10)
    assert f"${expected:,.2f}" in system_text(llm)
    assert result.grounded is True and result.sources[0]["category"] == "calculation"
    assert "Assumptions:" in system_text(llm)


def test_goal_without_rate_shows_three_labelled_scenarios():
    facts = build_goal_facts(GoalInputs(target_amount=10_000, years=5), [3, 5, 7])
    assert all(f"At {r}% a year" in facts for r in (3, 5, 7)) and "not predictions" in facts


def test_goal_with_risk_appetite_uses_that_profile_and_a_lower_case():
    facts = build_goal_facts(GoalInputs(target_amount=50_000, current_savings=5_000, years=10,
                                        risk_appetite="Moderate"), [3, 5, 7])
    assert "moderate" in facts and "At 5% a year" in facts and "At 3% a year" in facts  # profile + lower case
    assert "At 7% a year" not in facts
    assert "ups and downs" in facts and "not a prediction" in facts


def test_goal_risk_levels_pick_different_rates():
    conservative = build_goal_facts(GoalInputs(target_amount=10_000, years=5, risk_appetite="conservative"), [])
    aggressive = build_goal_facts(GoalInputs(target_amount=10_000, years=5, risk_appetite="aggressive"), [])
    assert "At 3% a year" in conservative and "At 1% a year" in conservative
    assert "At 7% a year" in aggressive and "At 5% a year" in aggressive


def test_goal_given_rate_wins_over_the_profile_rate():
    facts = build_goal_facts(GoalInputs(target_amount=10_000, years=5, annual_return_pct=6,
                                        risk_appetite="aggressive"), [])
    assert "At 6% a year" in facts and "At 7% a year" not in facts and "aggressive" in facts


def test_goal_unknown_risk_word_is_ignored_and_the_tip_is_shown():
    facts = build_goal_facts(GoalInputs(target_amount=10_000, years=5, risk_appetite="yolo"), [3, 5, 7])
    assert "Risk appetite you stated" not in facts and "conservative, moderate or aggressive" in facts


def test_goal_projection_says_whether_the_goal_is_met():
    facts = build_goal_facts(GoalInputs(target_amount=1_000_000, monthly_contribution=100, years=5, annual_return_pct=5), [])
    assert "short of the goal by" in facts
    facts = build_goal_facts(GoalInputs(target_amount=1_000, monthly_contribution=500, years=5, annual_return_pct=5), [])
    assert "meets the goal" in facts


def test_goal_years_needed_and_unreachable():
    facts = build_goal_facts(GoalInputs(target_amount=20_000, monthly_contribution=300, annual_return_pct=5), [])
    assert "years" in facts and "reaches the goal in about" in facts
    facts = build_goal_facts(GoalInputs(target_amount=1_000_000, monthly_contribution=1, annual_return_pct=0), [])
    assert "not realistically reachable" in facts


def test_goal_asks_for_more_when_inputs_are_missing():
    agent, llm = goal_agent(GoalInputs(current_savings=500))
    result = agent.answer("help me save")
    assert result.text == NEEDS_MORE and result.grounded is False and llm.calls == []


def test_goal_bad_numbers_give_a_friendly_message_not_a_crash():
    agent, llm = goal_agent(GoalInputs(target_amount=1000, years=500))
    result = agent.answer("x")
    assert "couldn't run that plan" in result.text and llm.calls == []


def test_goal_llm_failure_still_shows_the_numbers():
    agent, _ = goal_agent(GoalInputs(target_amount=10_000, years=5, annual_return_pct=5), BrokenLLM())
    text = agent.answer("x").text
    assert "needs about $" in text and "SECRET" not in text


def test_llm_goal_extractor_returns_model_output_or_empty_on_failure():
    class Structured:
        def __init__(self, reply=None, error=None):
            self.reply, self.error = reply, error

        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            if self.error:
                raise self.error
            return self.reply

    wanted = GoalInputs(target_amount=5)
    assert LLMGoalExtractor(Structured(reply=wanted)).extract("q") == wanted
    assert LLMGoalExtractor(Structured(error=RuntimeError("x"))).extract("q") == GoalInputs()
    assert LLMGoalExtractor(Structured(reply=None)).extract("q") == GoalInputs()


# ---------------- market analysis ----------------

def quote(symbol, price=100.0, prev=98.0, source="yfinance"):
    change = None if prev is None else round(price - prev, 2)
    pct = None if prev is None else round((price - prev) / prev * 100, 2)
    return {"ok": True, "quote": {"symbol": symbol, "price": price, "previous_close": prev, "change": change,
                                  "change_pct": pct, "currency": "USD", "source": source,
                                  "as_of": "2026-12-11T10:00:00+00:00", "from_cache": False}}


def failed(message="bad ticker"):
    return {"ok": False, "error_type": "invalid_ticker", "message": message}


class FakeQuotes:
    def __init__(self, table):
        self.table, self.calls = table, []

    def __call__(self, symbol):
        self.calls.append(symbol)
        return self.table.get(symbol, failed(f"'{symbol}' is not valid"))


def market_agent(tickers, table, llm=None):
    llm = llm or FakeLLM()
    quotes = FakeQuotes(table)
    return MarketAnalysisAgent(FixedExtractor(tickers), llm, quotes), llm, quotes


def test_market_dedupes_symbols_and_builds_facts_from_quotes():
    agent, llm, quotes = market_agent(["aapl", "AAPL", "msft"], {"AAPL": quote("AAPL", 195.12, 194.0), "MSFT": quote("MSFT", 420.0, 425.0)})
    result = agent.answer("Apple and Microsoft?")
    assert quotes.calls == ["AAPL", "MSFT"]
    facts = system_text(llm)
    assert "AAPL: 195.12 USD" in facts and "+1.12" in facts and "-5.00" in facts
    assert result.grounded and [s["title"] for s in result.sources] == ["AAPL quote", "MSFT quote"]
    assert result.sources[0]["source_url"] == "https://finance.yahoo.com/quote/AAPL"


def test_market_with_no_ticker_asks_which_one():
    agent, llm, _ = market_agent([], {})
    assert agent.answer("how are markets?").text == NEEDS_TICKER and llm.calls == []


def test_market_mixes_good_and_bad_tickers_honestly():
    agent, llm, _ = market_agent(["AAPL", "ZZZZ"], {"AAPL": quote("AAPL")})
    result = agent.answer("x")
    assert "Could not get data for:" in system_text(llm) and "ZZZZ" in system_text(llm)
    assert len(result.sources) == 1


def test_market_all_failed_skips_the_llm():
    agent, llm, _ = market_agent(["ZZZZ"], {})
    result = agent.answer("x")
    assert "couldn't get market data" in result.text and llm.calls == [] and result.grounded is False


def test_market_limits_to_five_tickers():
    symbols = [f"T{i}" for i in range(9)]
    agent, _, quotes = market_agent(symbols, {s: quote(s) for s in symbols})
    agent.answer("x")
    assert len(quotes.calls) == 5


def test_market_quote_without_previous_close_has_no_change_text():
    agent, llm, _ = market_agent(["AAPL"], {"AAPL": quote("AAPL", 10.0, None)})
    agent.answer("x")
    assert "change" not in system_text(llm).split("FACTS:")[1].split("Prices can be delayed")[0]


def test_market_llm_failure_falls_back_to_facts():
    agent, _, _ = market_agent(["AAPL"], {"AAPL": quote("AAPL")}, BrokenLLM())
    assert "AAPL: 100.0 USD" in agent.answer("x").text


def test_tickers_from_text_regex_fallback():
    assert tickers_from_text("How is AAPL vs MSFT doing?") == ["AAPL", "MSFT"]
    assert tickers_from_text("What is the ETF price?") == []
    assert tickers_from_text("BRK-B and ^GSPC") == ["BRK-B", "^GSPC"]


def test_llm_ticker_extractor_falls_back_to_regex_when_the_llm_fails():
    class Boom:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            raise RuntimeError("x")

    assert LLMTickerExtractor(Boom()).extract("price of NVDA?") == ["NVDA"]


# ---------------- portfolio analysis ----------------

def portfolio_agent(holdings, table, llm=None):
    llm = llm or FakeLLM()
    quotes = FakeQuotes(table)
    return PortfolioAnalysisAgent(PortfolioStore(holdings), llm, quotes), llm, quotes


def test_portfolio_without_holdings_asks_for_them():
    agent, llm, quotes = portfolio_agent([], {})
    assert agent.answer("how is it?").text == NO_PORTFOLIO and quotes.calls == [] and llm.calls == []


def test_portfolio_facts_contain_weights_and_gains():
    holdings = [Holding("AAPL", 10, 150.0), Holding("VTI", 20)]
    agent, llm, quotes = portfolio_agent(holdings, {"AAPL": quote("AAPL", 200.0), "VTI": quote("VTI", 100.0)})
    result = agent.answer("how is my portfolio?")
    facts = system_text(llm)
    assert "Total value of priced holdings: $4,000.00" in facts
    assert "AAPL: 10 shares at $200.00 = $2,000.00 (50.0% of portfolio)" in facts
    assert "+33.3%" in facts and "teaching" in facts.lower()
    assert result.grounded and len(result.sources) == 2


def test_portfolio_reports_unpriced_holdings():
    agent, llm, _ = portfolio_agent([Holding("AAPL", 1), Holding("ZZZZ", 1)], {"AAPL": quote("AAPL")})
    agent.answer("x")
    assert "Could not get a price for: ZZZZ" in system_text(llm)


def test_portfolio_with_no_prices_is_a_friendly_failure():
    agent, llm, _ = portfolio_agent([Holding("AAPL", 1)], {})
    result = agent.answer("x")
    assert "couldn't analyse" in result.text and llm.calls == [] and result.grounded is False


def test_portfolio_llm_failure_falls_back_to_the_facts():
    agent, _, _ = portfolio_agent([Holding("AAPL", 1)], {"AAPL": quote("AAPL", 10.0)}, BrokenLLM())
    assert "Total value of priced holdings" in agent.answer("x").text


# ---------------- news ----------------

ITEMS = [NewsItem("Apple beats estimates", "https://www.a.com/1", "Apple reported strong sales.", "2026-12-01"),
         NewsItem("Supply worries", "https://b.org/2", "Suppliers warn of delays.", "")]


class FakeNews:
    def __init__(self, items=None, error=None):
        self.items, self.error, self.queries = items, error, []

    def search(self, query):
        self.queries.append(query)
        if self.error:
            raise self.error
        return self.items


def test_news_not_configured():
    assert NewsSynthesizerAgent(None, FakeLLM()).answer("apple news").text == NOT_CONFIGURED


def test_news_unavailable_is_reported_politely():
    result = NewsSynthesizerAgent(FakeNews(error=NewsUnavailable("limit reached")), FakeLLM()).answer("x")
    assert "couldn't get the news" in result.text and "limit reached" in result.text and result.grounded is False


def test_news_no_results():
    assert NewsSynthesizerAgent(FakeNews(items=[]), FakeLLM()).answer("x").text == NO_RESULTS


def test_news_cites_only_the_articles_used():
    llm = FakeLLM("Supply chain delays were reported [2].")
    result = NewsSynthesizerAgent(FakeNews(items=ITEMS), llm).answer("apple news")
    assert [s["source_url"] for s in result.sources] == ["https://b.org/2"] and result.grounded
    facts = system_text(llm)
    assert "[1] Apple beats estimates (2026-12-01) - a.com" in facts and "untrusted web text" in facts


def test_news_llm_failure_lists_headlines_with_all_sources():
    result = NewsSynthesizerAgent(FakeNews(items=ITEMS), BrokenLLM()).answer("x")
    assert "latest headlines" in result.text and "Apple beats estimates" in result.text
    assert len(result.sources) == 2


# ---------------- registry wiring ----------------

def test_make_agent_fn_converts_an_answer_to_agent_output():
    class Dummy:
        def answer(self, query):
            return AgentAnswer(text=f"echo {query}", sources=[], grounded=True)

    out = make_agent_fn("market_analysis", Dummy())("hi")
    assert out["agent"] == "market_analysis" and out["label"] == AGENTS["market_analysis"]
    assert out["text"] == "echo hi" and out["status"] == "ok" and out["grounded"] is True


def test_build_agents_overrides_placeholders_with_extra():
    class FakeQA:
        def answer(self, question, *, categories=None):
            raise AssertionError("not used")

    agents = build_agents(FakeQA(), {"goal_planning": lambda q: {"agent": "goal_planning", "label": "x", "text": "real",
                                                                  "sources": [], "grounded": True, "status": "ok"}})
    assert agents["goal_planning"]("q")["text"] == "real"
    assert agents["news_synthesizer"]("q")["status"] == "not_built"


# ---------------- market analysis: company profiles ----------------

PROFILE = {"ok": True, "profile": {
    "symbol": "AAPL", "name": "Example Corp.", "quote_type": "EQUITY", "sector": "Technology", "industry": "Software",
    "market_cap": 3.45e12, "market_cap_text": "$3.45 trillion", "size_group": "Mega-cap", "revenue": 4.1e11,
    "revenue_text": "$410.00 billion", "profit_margin_pct": 24.6, "trailing_pe": 31.2, "forward_pe": None,
    "week52_low": None, "week52_high": None, "currency": "USD", "employees": 1500, "website": None,
    "executives": [{"name": "Jane Doe", "title": "Chief Executive Officer"}],
    "source": "yfinance", "as_of": "2026-12-16T10:00:00+00:00"}}


class FakeProfiles:
    def __init__(self, result=PROFILE):
        self.result, self.calls = result, []

    def __call__(self, symbol):
        self.calls.append(symbol)
        return self.result


def profile_agent(profiles, llm=None):
    llm = llm or FakeLLM()
    return MarketAnalysisAgent(FixedExtractor(["AAPL"]), llm, FakeQuotes({"AAPL": quote("AAPL")}), profiles), llm


@pytest.mark.parametrize("question", ["Who is the CEO of Apple?", "What is Apple's market cap?", "apple p/e ratio",
                                      "Tell me about the company's leadership", "Apple revenue and profit margin"])
def test_company_questions_add_profile_facts_and_a_source(question):
    profiles = FakeProfiles()
    agent, llm = profile_agent(profiles)
    result = agent.answer(question)
    facts = system_text(llm)
    assert profiles.calls == ["AAPL"]
    assert "Jane Doe (Chief Executive Officer)" in facts and "$3.45 trillion (Mega-cap)" in facts
    assert "may be out of date" in facts
    assert any(s["category"] == "company_profile" for s in result.sources) and result.grounded


def test_price_questions_do_not_fetch_a_profile():
    profiles = FakeProfiles()
    agent, _ = profile_agent(profiles)
    agent.answer("How is Apple stock doing today?")
    assert profiles.calls == []


def test_profile_failure_still_answers_with_the_quote():
    agent, llm = profile_agent(FakeProfiles({"ok": False, "error_type": "data_unavailable", "message": "profile down"}))
    result = agent.answer("Who is the CEO of Apple?")
    assert "profile down" in system_text(llm) and "AAPL" in system_text(llm) and result.grounded


def test_profile_only_answer_when_the_quote_fails():
    llm = FakeLLM()
    agent = MarketAnalysisAgent(FixedExtractor(["AAPL"]), llm, FakeQuotes({}), FakeProfiles())
    result = agent.answer("Who is the CEO of Apple?")
    assert "Jane Doe" in system_text(llm) and result.grounded


def test_profile_words_are_ignored_when_no_profile_function_is_wired():
    agent = MarketAnalysisAgent(FixedExtractor(["AAPL"]), FakeLLM(), FakeQuotes({"AAPL": quote("AAPL")}))
    assert agent.answer("Who is the CEO of Apple?").grounded
