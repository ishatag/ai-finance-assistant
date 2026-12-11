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


def test_app_starts_with_three_tabs_and_the_disclaimer(assistant):
    at = start()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Chat", "Portfolio", "Market overview"]
    assert any(DISCLAIMER in info.value for info in at.info)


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
    assert [t.label for t in at.tabs] == ["Chat", "Portfolio", "Market overview"]
