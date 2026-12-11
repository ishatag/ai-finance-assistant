from types import SimpleNamespace

from src.workflow.router import ROUTER_PROMPT, LLMRouter, format_history, normalize_plan
from src.workflow.state import AGENTS, MAX_AGENTS, AgentName, AgentTask, RoutePlan


def plan(*pairs):
    return RoutePlan(tasks=[AgentTask(agent=a, query=q) for a, q in pairs])


class FakeStructuredLLM:
    """Mimics ChatOpenAI(...).with_structured_output(RoutePlan)."""

    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.calls = reply, error, []

    def with_structured_output(self, schema):
        assert schema is RoutePlan
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return self.reply


def test_agent_names_match_literal_type():
    from typing import get_args

    assert set(get_args(AgentName)) == set(AGENTS)


def test_normalize_keeps_a_valid_plan():
    p = normalize_plan(plan(("finance_qa", "What is an ETF?")), "x")
    assert [(t.agent, t.query) for t in p.tasks] == [("finance_qa", "What is an ETF?")]


def test_normalize_drops_duplicates_and_clips_to_max():
    names = list(AGENTS)
    p = normalize_plan(plan(*[(n, "q") for n in names], ("finance_qa", "again")), "x")
    assert len(p.tasks) == MAX_AGENTS
    assert len({t.agent for t in p.tasks}) == MAX_AGENTS


def test_normalize_empty_or_none_falls_back_to_finance_qa():
    for bad in (None, RoutePlan(tasks=[]), SimpleNamespace(tasks=None)):
        p = normalize_plan(bad, "my question")
        assert [(t.agent, t.query) for t in p.tasks] == [("finance_qa", "my question")]


def test_normalize_blank_query_uses_original_question():
    p = normalize_plan(plan(("tax_education", "   ")), "original")
    assert p.tasks[0].query == "original"


def test_normalize_skips_unknown_agent_objects():
    fake = SimpleNamespace(tasks=[SimpleNamespace(agent="made_up", query="q"),
                                  SimpleNamespace(agent="goal_planning", query="save?")])
    assert [t.agent for t in normalize_plan(fake, "x").tasks] == ["goal_planning"]


def test_llm_router_returns_the_models_plan():
    llm = FakeStructuredLLM(plan(("market_analysis", "AAPL price"), ("news_synthesizer", "AAPL news")))
    result = LLMRouter(llm).route("How is Apple doing?", [])
    assert [t.agent for t in result.tasks] == ["market_analysis", "news_synthesizer"]


def test_llm_router_survives_llm_failure():
    result = LLMRouter(FakeStructuredLLM(error=RuntimeError("boom sk-SECRET"))).route("hello", [])
    assert [t.agent for t in result.tasks] == ["finance_qa"]


def test_llm_router_survives_unparseable_reply():
    assert LLMRouter(FakeStructuredLLM(reply=None)).route("hello", []).tasks[0].agent == "finance_qa"


def test_router_prompt_includes_history_and_rules():
    llm = FakeStructuredLLM(plan(("finance_qa", "q")))
    history = [{"role": "user", "content": "What is a Roth IRA?"}, {"role": "assistant", "content": "A Roth IRA is..."}]
    LLMRouter(llm).route("and a traditional one?", history)
    system, human = llm.calls[0]
    assert system.content == ROUTER_PROMPT
    assert "User: What is a Roth IRA?" in human.content
    assert "Latest question: and a traditional one?" in human.content


def test_format_history_limits_turns_and_length():
    history = [{"role": "user", "content": f"m{i}"} for i in range(10)]
    text = format_history(history, max_turns=3)
    assert text.count("User:") == 3 and "m9" in text and "m6" not in text
    assert len(format_history([{"role": "user", "content": "x" * 900}], max_chars=50)) < 70
    assert format_history(None) == ""
