"""Agent registry: maps each agent name to a function  query -> AgentOutput.

Why a registry? The graph does not care HOW an agent works, only that it takes a question string
and returns an AgentOutput. So adding an agent in Phase 5 is: write it, add one line here.

Built: finance_qa (Phase 3), tax_education (the same RAG agent limited to tax-related articles),
and the four data agents of Phase 5, passed in through `extra` (see assistant.py). Anything not
passed in stays an honest placeholder.
"""

from collections.abc import Callable

from src.agents.finance_qa import FinanceQAAgent
from src.workflow.state import AGENTS, AgentOutput

AgentFn = Callable[[str], AgentOutput]

TAX_CATEGORIES = ["taxes", "retirement_accounts"]


def make_qa_agent_fn(name: str, agent: FinanceQAAgent, categories: list[str] | None = None) -> AgentFn:
    def run(query: str) -> AgentOutput:
        result = agent.answer(query, categories=categories)
        return AgentOutput(
            agent=name, label=AGENTS[name], text=result.answer, sources=result.sources,
            grounded=result.grounded, status="ok",
        )

    return run


def make_agent_fn(name: str, agent) -> AgentFn:
    """Wrap any object with .answer(query) -> AgentAnswer (the Phase 5 agents) as a graph agent."""

    def run(query: str) -> AgentOutput:
        result = agent.answer(query)
        return AgentOutput(
            agent=name, label=AGENTS[name], text=result.text, sources=result.sources,
            grounded=result.grounded, status="ok",
        )

    return run


def make_placeholder(name: str) -> AgentFn:
    def run(query: str) -> AgentOutput:
        return AgentOutput(
            agent=name, label=AGENTS[name],
            text=f"The {AGENTS[name]} agent isn't built yet (planned for Phase 5), so I can't answer that part yet.",
            sources=[], grounded=False, status="not_built",
        )

    return run


def build_agents(qa_agent: FinanceQAAgent, extra: dict[str, AgentFn] | None = None) -> dict[str, AgentFn]:
    """Every agent name gets an entry. Anything not built or passed in stays an honest placeholder.
    `extra` lets the caller supply the data agents (market, portfolio, goals, news)."""
    registry: dict[str, AgentFn] = {name: make_placeholder(name) for name in AGENTS}
    registry["finance_qa"] = make_qa_agent_fn("finance_qa", qa_agent)
    registry["tax_education"] = make_qa_agent_fn("tax_education", qa_agent, TAX_CATEGORIES)
    registry.update(extra or {})
    return registry


def run_agent_task(agents: dict[str, AgentFn], task: dict) -> AgentOutput:
    """Run one agent. A failing agent must not take down the whole answer, so errors become a
    friendly section. The exception text is never shown (it could contain a key or a URL)."""
    name, query = task.get("agent", ""), task.get("query", "")
    fn = agents.get(name)
    label = AGENTS.get(name, name)
    if fn is None:
        return AgentOutput(agent=name, label=label, text=f"I don't have an agent called '{name}'.",
                           sources=[], grounded=False, status="error")
    try:
        return fn(query)
    except Exception:  # noqa: BLE001
        return AgentOutput(agent=name, label=label,
                           text=f"The {label} agent hit a problem and couldn't answer this part. Please try again.",
                           sources=[], grounded=False, status="error")
