"""The one object the UI will use:  FinanceAssistant().ask("question", history) -> FinalAnswer.

Memory design: the graph itself is stateless. The caller (command line now, Streamlit later) keeps
the chat history and passes it in on every turn. That is simple, easy to test, and one chat never
leaks into another.

The portfolio is the one piece of state the assistant holds: `assistant.portfolio_store`. The UI
fills it; the portfolio agent reads it.
"""

from src.core.guardrails import check_input, strip_advice
from src.core.portfolio import PortfolioStore
from src.workflow.agents import build_agents, make_agent_fn
from src.workflow.router import LLMRouter, Router
from src.workflow.synthesizer import FinalAnswer

EMPTY_MESSAGE = "Please type a finance question, for example: What is an ETF?"


class FinanceAssistant:
    def __init__(self, graph, portfolio_store: PortfolioStore | None = None):
        self._graph = graph
        self.portfolio_store = portfolio_store or PortfolioStore()

    def ask(self, question: str, history: list[dict] | None = None) -> FinalAnswer:
        question = (question or "").strip()
        if not question:
            section = {"agent": "none", "label": "", "text": EMPTY_MESSAGE, "sources": [],
                       "grounded": False, "status": "ok"}
            return FinalAnswer(sections=[section], routed_to=[])
        verdict = check_input(question)
        if not verdict.allowed:  # blocked before any model or tool sees the text
            section = {"agent": "guardrail", "label": "Safety check", "text": verdict.message, "sources": [],
                       "grounded": False, "status": "ok"}
            return FinalAnswer(sections=[section], routed_to=[])
        state = self._graph.invoke({"question": question, "history": history or []})
        answer = FinalAnswer.from_dict(state["final"])
        for section in answer.sections:  # the last line of defence, whatever an agent wrote
            section["text"], _ = strip_advice(section["text"])
        if verdict.notice and answer.sections:
            answer.sections[0]["text"] = f"{verdict.notice}\n\n{answer.sections[0]['text']}"
        return answer


def build_production_agents(llm, knowledge_base, portfolio_store: PortfolioStore) -> dict:
    """Wire all six agents with real services (OpenAI, Chroma, yfinance, Tavily)."""
    from src.agents.finance_qa import FinanceQAAgent
    from src.agents.goal_planning import GoalPlanningAgent, LLMGoalExtractor
    from src.agents.market_analysis import LLMTickerExtractor, MarketAnalysisAgent
    from src.agents.news_synthesizer import NewsSynthesizerAgent
    from src.agents.portfolio_analysis import PortfolioAnalysisAgent
    from src.core.config import load_config
    from src.data.company import safe_get_company_profile
    from src.data.market_data import safe_get_quote
    from src.data.news import build_news_client

    config = load_config()
    extra = {
        "goal_planning": make_agent_fn("goal_planning", GoalPlanningAgent(
            LLMGoalExtractor(llm), llm, config.get("goal_planning", {}).get("scenario_rates_pct"))),
        "market_analysis": make_agent_fn("market_analysis", MarketAnalysisAgent(
            LLMTickerExtractor(llm), llm, safe_get_quote, safe_get_company_profile)),
        "portfolio_analysis": make_agent_fn("portfolio_analysis", PortfolioAnalysisAgent(
            portfolio_store, llm, safe_get_quote)),
        "news_synthesizer": make_agent_fn("news_synthesizer", NewsSynthesizerAgent(
            build_news_client(config), llm)),
    }
    return build_agents(FinanceQAAgent(knowledge_base, llm), extra)


def build_assistant(router: Router | None = None, agents: dict | None = None,
                    portfolio_store: PortfolioStore | None = None) -> FinanceAssistant:
    """Production wiring. Tests pass their own fake router/agents instead."""
    from src.workflow.graph import build_graph  # imported here so the rest of the file needs no LangGraph

    store = portfolio_store or PortfolioStore()
    if router is None or agents is None:
        from src.core.llm import get_llm
        from src.rag.factory import get_knowledge_base

        llm = get_llm()
        router = router or LLMRouter(llm)
        agents = agents or build_production_agents(llm, get_knowledge_base(), store)
    return FinanceAssistant(build_graph(router, agents), store)
