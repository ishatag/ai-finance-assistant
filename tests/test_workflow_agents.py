from src.agents.finance_qa import QAResult
from src.workflow.agents import TAX_CATEGORIES, build_agents, make_placeholder, run_agent_task
from src.workflow.state import AGENTS


class FakeQA:
    def __init__(self):
        self.calls = []

    def answer(self, question, *, categories=None):
        self.calls.append((question, categories))
        return QAResult(answer="An ETF is a basket [1].", sources=[{"title": "ETF", "source_name": "S",
                        "source_url": "https://x", "category": "investing_basics"}], grounded=True)


def test_registry_has_every_agent():
    assert set(build_agents(FakeQA())) == set(AGENTS)


def test_finance_qa_wraps_the_phase3_agent():
    qa = FakeQA()
    out = build_agents(qa)["finance_qa"]("what is an ETF")
    assert out["text"].startswith("An ETF") and out["grounded"] is True and out["status"] == "ok"
    assert out["label"] == "Finance Q&A" and out["sources"][0]["title"] == "ETF"
    assert qa.calls == [("what is an ETF", None)]


def test_tax_education_limits_search_to_tax_categories():
    qa = FakeQA()
    build_agents(qa)["tax_education"]("capital gains?")
    assert qa.calls == [("capital gains?", TAX_CATEGORIES)]


def test_placeholders_are_honest():
    out = make_placeholder("portfolio_analysis")("how is my portfolio?")
    assert out["status"] == "not_built" and out["grounded"] is False and out["sources"] == []
    assert "isn't built yet" in out["text"]


def test_run_agent_task_unknown_agent_is_an_error_section():
    out = run_agent_task({}, {"agent": "nope", "query": "q"})
    assert out["status"] == "error"


def test_run_agent_task_isolates_crashes_and_hides_details():
    def boom(query):
        raise RuntimeError("401 bad key sk-SECRET")

    out = run_agent_task({"finance_qa": boom}, {"agent": "finance_qa", "query": "q"})
    assert out["status"] == "error"
    assert "SECRET" not in out["text"] and "401" not in out["text"]
