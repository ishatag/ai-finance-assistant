"""Shared vocabulary for the workflow: agent names, the router's plan, and the graph state.

A "plan" is the router's decision: which agents to call and what to ask each one.
"""

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

# key -> human label. The keys are what the router returns and what the registry uses.
AGENTS: dict[str, str] = {
    "finance_qa": "Finance Q&A",
    "portfolio_analysis": "Portfolio Analysis",
    "market_analysis": "Market Analysis",
    "goal_planning": "Goal Planning",
    "news_synthesizer": "News Synthesizer",
    "tax_education": "Tax Education",
}
DEFAULT_AGENT = "finance_qa"  # safest fallback: it refuses politely when it has no source
MAX_AGENTS = 3  # more than this per question is almost always a routing mistake

# Must list the same names as AGENTS (a test checks this). Literal lets the LLM's structured
# output be validated: it cannot invent an agent that does not exist.
AgentName = Literal[
    "finance_qa", "portfolio_analysis", "market_analysis", "goal_planning", "news_synthesizer", "tax_education"
]


class AgentTask(BaseModel):
    agent: AgentName = Field(description="Which agent should handle this part of the question")
    query: str = Field(description="A complete, self-contained question for that agent")


class RoutePlan(BaseModel):
    tasks: list[AgentTask] = Field(description="One task per agent needed; usually just one")


class AgentOutput(TypedDict):
    """What every agent node returns (plain dict so LangGraph can store it)."""

    agent: str
    label: str
    text: str
    sources: list[dict]  # [{title, source_name, source_url, category}]
    grounded: bool
    status: str  # "ok" | "not_built" | "error"


class GraphState(TypedDict, total=False):
    question: str
    history: list[dict]  # [{"role": "user"|"assistant", "content": "..."}] passed in by the UI
    plan: list[dict]  # [{"agent": ..., "query": ...}] written by the router node
    # Reducer: results from parallel agents are APPENDED, not overwritten. Without it the last
    # agent to finish would erase the others.
    results: Annotated[list[AgentOutput], operator.add]
    final: dict
