"""These tests need LangGraph (pip install -r requirements.txt). They skip if it is missing."""

import pytest

pytest.importorskip("langgraph")

from src.workflow.assistant import EMPTY_MESSAGE, FinanceAssistant  # noqa: E402
from src.workflow.graph import build_graph  # noqa: E402
from src.workflow.state import AgentTask, RoutePlan  # noqa: E402


class FakeRouter:
    def __init__(self, *pairs):
        self.pairs, self.seen = pairs, []

    def route(self, question, history):
        self.seen.append((question, history))
        return RoutePlan(tasks=[AgentTask(agent=a, query=q) for a, q in self.pairs])


def fake_agent(name, text, calls=None):
    def run(query):
        if calls is not None:
            calls.append((name, query))
        return {"agent": name, "label": name, "text": f"{text}: {query}", "sources": [],
                "grounded": True, "status": "ok"}

    return run


def make_assistant(router, agents):
    return FinanceAssistant(build_graph(router, agents))


def test_single_agent_flow():
    router = FakeRouter(("finance_qa", "What is an ETF?"))
    answer = make_assistant(router, {"finance_qa": fake_agent("finance_qa", "basket")}).ask("what is etf")
    assert answer.routed_to == ["finance_qa"]
    assert answer.text == "basket: What is an ETF?"


def test_two_agents_both_run_and_both_appear():
    calls = []
    router = FakeRouter(("finance_qa", "q1"), ("tax_education", "q2"))
    agents = {"finance_qa": fake_agent("finance_qa", "A", calls), "tax_education": fake_agent("tax_education", "B", calls)}
    answer = make_assistant(router, agents).ask("big question")
    assert sorted(calls) == [("finance_qa", "q1"), ("tax_education", "q2")]
    assert answer.routed_to == ["finance_qa", "tax_education"]  # router order, stable
    assert len(answer.sections) == 2


def test_history_reaches_the_router():
    router = FakeRouter(("finance_qa", "q"))
    history = [{"role": "user", "content": "hi"}]
    make_assistant(router, {"finance_qa": fake_agent("finance_qa", "x")}).ask("follow up", history)
    assert router.seen == [("follow up", history)]


def test_results_do_not_leak_between_questions():
    router = FakeRouter(("finance_qa", "q"))
    assistant = make_assistant(router, {"finance_qa": fake_agent("finance_qa", "x")})
    assert len(assistant.ask("one").sections) == 1
    assert len(assistant.ask("two").sections) == 1


def test_failing_agent_does_not_break_the_answer():
    def boom(query):
        raise RuntimeError("secret")

    router = FakeRouter(("finance_qa", "q"), ("tax_education", "q"))
    agents = {"finance_qa": fake_agent("finance_qa", "fine"), "tax_education": boom}
    answer = make_assistant(router, agents).ask("x")
    statuses = {s["agent"]: s["status"] for s in answer.sections}
    assert statuses == {"finance_qa": "ok", "tax_education": "error"}


def test_empty_question_skips_the_graph():
    router = FakeRouter(("finance_qa", "q"))
    answer = make_assistant(router, {}).ask("   ")
    assert answer.text == EMPTY_MESSAGE and router.seen == []
