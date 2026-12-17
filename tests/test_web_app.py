"""Headless tests of the real Streamlit app. They need Streamlit (pip install -r requirements.txt)
and skip themselves if it is missing. The assistant and all market data are replaced with fakes, so
nothing touches the network or costs money."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src.core.guardrails import DISCLAIMER  # noqa: E402
from src.core.portfolio import PortfolioStore  # noqa: E402
from src.workflow.synthesizer import FinalAnswer, synthesize  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "src" / "web_app" / "app.py")


class FakeAssistant:
    def __init__(self):
        self.portfolio_store = PortfolioStore()
        self.questions = []

    def ask(self, question, history=None):
        self.questions.append(question)
        section = {"agent": "finance_qa", "label": "Finance Q&A", "text": f"Fake answer to: {question}",
                   "sources": [{"title": "Fake source", "source_name": "Test", "source_url": "https://example.gov/x",
                                "category": "c"}], "grounded": True, "status": "ok"}
        return FinalAnswer.from_dict(synthesize([section], ["finance_qa"]))


def fake_quote(symbol):
    return {"ok": True, "quote": {"symbol": symbol, "price": 100.0, "previous_close": 98.0, "change": 2.0,
                                  "change_pct": 2.04, "currency": "USD", "source": "yfinance",
                                  "as_of": "2026-12-11T10:00:00+00:00", "from_cache": False}}


def fake_history(symbol, period="1mo", service=None):
    return {"ok": True, "points": [{"date": "2026-12-01", "close": 1.0}, {"date": "2026-12-02", "close": 2.0}]}


@pytest.fixture
def assistant(monkeypatch):
    fake = FakeAssistant()
    monkeypatch.setattr("src.workflow.assistant.build_assistant", lambda *a, **k: fake)
    monkeypatch.setattr("src.data.market_data.safe_get_quote", fake_quote)
    monkeypatch.setattr("src.data.history.safe_get_history", fake_history)
    return fake


def start() -> AppTest:
    return AppTest.from_file(APP, default_timeout=30).run()


def test_app_starts_with_four_tabs_and_the_disclaimer(assistant):
    at = start()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Chat", "Portfolio", "Market overview", "Glossary"]
    assert any(DISCLAIMER in m.value for m in at.markdown)


def test_asking_a_question_shows_the_answer_and_disclaimer(assistant):
    at = start()
    at.chat_input[0].set_value("What is an ETF?").run()
    assert not at.exception
    assert assistant.questions == ["What is an ETF?"]
    assert any("Fake answer to: What is an ETF?" in m.value for m in at.markdown)
    assert any(DISCLAIMER in c.value for c in at.caption)


def test_example_button_in_the_sidebar_asks_that_question(assistant):
    at = start()
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert len(assistant.questions) == 1


def test_analyzing_an_empty_portfolio_shows_a_friendly_error(assistant):
    at = start()
    at.button(key="analyze").click().run()
    assert not at.exception
    assert any("at least one holding" in e.value for e in at.error)


def test_app_still_works_when_the_assistant_cannot_start(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no key")

    monkeypatch.setattr("src.workflow.assistant.build_assistant", boom)
    monkeypatch.setattr("src.data.market_data.safe_get_quote", fake_quote)
    monkeypatch.setattr("src.data.history.safe_get_history", fake_history)
    at = start()
    assert not at.exception
    assert any("could not start" in e.value.lower() for e in at.error)
    assert [t.label for t in at.tabs] == ["Chat", "Portfolio", "Market overview", "Glossary"]


def fake_company(symbol):
    return {"ok": True, "profile": {
        "symbol": symbol, "name": "Example Corp.", "quote_type": "EQUITY", "sector": "Technology", "industry": "Software",
        "website": "https://example.com", "employees": 1500, "market_cap": 3.45e12, "market_cap_text": "$3.45 trillion",
        "size_group": "Mega-cap", "trailing_pe": 31.2, "forward_pe": None, "revenue": 4.1e11,
        "revenue_text": "$410.00 billion", "profit_margin_pct": 24.6, "week52_low": 150.5, "week52_high": 260.25,
        "currency": "USD", "source": "yfinance", "as_of": "2026-12-16T10:00:00+00:00",
        "executives": [{"name": "Jane Doe", "title": "Chief Executive Officer"}]}}


def test_company_profile_panel_on_the_portfolio_tab(assistant, monkeypatch):
    monkeypatch.setattr("src.data.company.safe_get_company_profile", fake_company)
    at = start()
    at.button(key="load_sample").click().run()
    at.button(key="analyze").click().run()
    assert not at.exception
    assert not any("Example Corp." in m.value for m in at.markdown)  # nothing fetched until the button is pressed
    at.button(key="portfolio_company_show").click().run()
    assert not at.exception
    assert any("Example Corp." in m.value for m in at.markdown)
    assert any(m.label == "Market cap" and m.value == "$3.45 trillion" for m in at.metric)


def test_company_profile_panel_shows_errors_politely(assistant, monkeypatch):
    monkeypatch.setattr("src.data.company.safe_get_company_profile",
                        lambda s: {"ok": False, "error_type": "data_unavailable", "message": "Company information is temporarily unavailable."})
    at = start()
    at.button(key="load_sample").click().run()
    at.button(key="analyze").click().run()
    at.button(key="portfolio_company_show").click().run()
    assert not at.exception
    assert any("temporarily unavailable" in i.value for i in at.info)


def test_company_profile_panel_on_the_market_tab(assistant, monkeypatch):
    monkeypatch.setattr("src.data.company.safe_get_company_profile", fake_company)
    at = start()
    at.button(key="market_company_show").click().run()
    assert not at.exception
    assert any(m.label == "Market cap" for m in at.metric)


def test_glossary_tab_lists_terms_and_button_asks_the_chat(assistant):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("FOMO" in m.value for m in at.markdown)
    next(b for b in at.button if b.key == "gloss_FOMO").click().run()
    assert assistant.questions == ["What does FOMO mean in investing?"]
