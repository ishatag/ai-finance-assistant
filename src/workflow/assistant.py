"""The one object the UI will use:  FinanceAssistant().ask("question", history) -> FinalAnswer.

Memory design: the graph itself is stateless. The caller (command line now, Streamlit later) keeps
the chat history and passes it in on every turn. That is simple, easy to test, and one chat never
leaks into another.
"""

from src.workflow.agents import build_agents
from src.workflow.graph import build_graph
from src.workflow.router import LLMRouter, Router
from src.workflow.synthesizer import FinalAnswer

EMPTY_MESSAGE = "Please type a finance question, for example: What is an ETF?"


class FinanceAssistant:
    def __init__(self, graph):
        self._graph = graph

    def ask(self, question: str, history: list[dict] | None = None) -> FinalAnswer:
        question = (question or "").strip()
        if not question:
            section = {"agent": "none", "label": "", "text": EMPTY_MESSAGE, "sources": [],
                       "grounded": False, "status": "ok"}
            return FinalAnswer(sections=[section], routed_to=[])
        state = self._graph.invoke({"question": question, "history": history or []})
        return FinalAnswer.from_dict(state["final"])


def build_assistant(router: Router | None = None, agents: dict | None = None) -> FinanceAssistant:
    """Production wiring. Tests pass their own fake router/agents instead."""
    if router is None or agents is None:
        from src.agents.finance_qa import FinanceQAAgent
        from src.core.llm import get_llm
        from src.rag.factory import get_knowledge_base

        llm = get_llm()
        router = router or LLMRouter(llm)
        agents = agents or build_agents(FinanceQAAgent(get_knowledge_base(), llm))
    return FinanceAssistant(build_graph(router, agents))
