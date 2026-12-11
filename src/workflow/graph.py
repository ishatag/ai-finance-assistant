"""The LangGraph workflow. This file is deliberately thin: it only WIRES the pieces together.
The decisions live in router.py, agents.py and synthesizer.py, which are plain Python and are
tested without LangGraph.

    START -> route -> (fan out with Send) -> run_agent x N  (in parallel) -> synthesize -> END

How the fan-out works: the conditional edge after `route` returns one Send(...) per task. Each
Send starts its own copy of `run_agent` with its own input. All copies run in the same "step",
and LangGraph waits for every one of them before moving to `synthesize`, so the synthesizer runs
exactly ONCE even if agents finish at different times.
"""

from langgraph.graph import END, START, StateGraph

try:  # location of Send changed between LangGraph versions
    from langgraph.types import Send
except ImportError:  # pragma: no cover
    from langgraph.constants import Send

from src.workflow.agents import AgentFn, run_agent_task
from src.workflow.router import Router
from src.workflow.state import GraphState
from src.workflow.synthesizer import synthesize


def build_graph(router: Router, agents: dict[str, AgentFn], checkpointer=None):
    def route_node(state: GraphState) -> dict:
        plan = router.route(state["question"], state.get("history", []))
        return {"plan": [task.model_dump() for task in plan.tasks]}

    def fan_out(state: GraphState) -> list:
        return [Send("run_agent", {"agent": t["agent"], "query": t["query"]}) for t in state["plan"]]

    def run_agent_node(task: dict) -> dict:
        # `task` is the Send payload, not the whole state. The returned list is appended to
        # state["results"] by the reducer.
        return {"results": [run_agent_task(agents, task)]}

    def synthesize_node(state: GraphState) -> dict:
        order = [t["agent"] for t in state["plan"]]
        return {"final": synthesize(state.get("results", []), order)}

    graph = StateGraph(GraphState)
    graph.add_node("route", route_node)
    graph.add_node("run_agent", run_agent_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", fan_out, ["run_agent"])
    graph.add_edge("run_agent", "synthesize")
    graph.add_edge("synthesize", END)
    return graph.compile(checkpointer=checkpointer)
