"""The MCP server: registers the functions in tools.py so any MCP client can use them.

Run it (stdio transport, which is what Claude Desktop and most clients use):
    python -m src.mcp_server.server

It works with both the 1.x and 2.x versions of the official `mcp` Python package, which named the
server class differently (FastMCP in 1.x, MCPServer in 2.x).
"""

import logging
import sys

from src.core.guardrails import DISCLAIMER
from src.mcp_server import tools

try:  # mcp 2.x
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

SERVER_NAME = "ai-finance-assistant"
INSTRUCTIONS = (
    "Finance EDUCATION tools: live quotes and price history, company profiles, portfolio analysis, savings-goal projections, "
    "a searchable library of finance articles with source links, and recent news. Numbers come from code; "
    "explanations should cite the returned sources. This is education, not financial advice: never tell the "
    "user what to buy, sell or hold."
)


def build_server():
    server = _Server(SERVER_NAME, instructions=INSTRUCTIONS)

    # Thin wrappers: they expose only the public parameters. The extra arguments in tools.py
    # (quote_fn, knowledge_base, ...) exist so tests can inject fakes and must not reach clients.
    @server.tool(name="get_quote", description=tools.get_quote.__doc__)
    def get_quote(symbol: str) -> dict:
        return tools.get_quote(symbol)

    @server.tool(name="get_price_history", description=tools.get_price_history.__doc__)
    def get_price_history(symbol: str, period: str = "1mo") -> dict:
        return tools.get_price_history(symbol, period)

    @server.tool(name="get_company_profile", description=tools.get_company_profile.__doc__)
    def get_company_profile(symbol: str) -> dict:
        return tools.get_company_profile(symbol)

    @server.tool(name="analyze_portfolio", description=tools.analyze_portfolio.__doc__)
    def analyze_portfolio(holdings: list[dict]) -> dict:
        return tools.analyze_portfolio(holdings)

    @server.tool(name="plan_goal", description=tools.plan_goal.__doc__)
    def plan_goal(target_amount: float | None = None, current_savings: float | None = None,
                  monthly_contribution: float | None = None, years: float | None = None,
                  annual_return_pct: float | None = None, risk_appetite: str | None = None) -> dict:
        return tools.plan_goal(target_amount, current_savings, monthly_contribution, years, annual_return_pct,
                               risk_appetite)

    @server.tool(name="search_knowledge", description=tools.search_knowledge.__doc__)
    def search_knowledge(question: str, categories: list[str] | None = None, max_results: int = 4) -> dict:
        return tools.search_knowledge(question, categories, max_results)

    @server.tool(name="list_categories", description=tools.list_categories.__doc__)
    def list_categories() -> dict:
        return tools.list_categories()

    @server.tool(name="get_news", description=tools.get_news.__doc__)
    def get_news(query: str) -> dict:
        return tools.get_news(query)

    @server.resource("finance://disclaimer")
    def disclaimer() -> str:
        """The education-not-advice statement that goes with every answer."""
        return DISCLAIMER

    @server.prompt()
    def explain_to_beginner(topic: str) -> str:
        """A ready-made request: explain a finance topic simply, using the knowledge base."""
        return (f"Explain '{topic}' to a complete beginner in plain language. First call search_knowledge, "
                "use only what it returns, and cite the source links. Finish with the disclaimer. "
                "Do not give personal advice.")

    return server


def main() -> None:
    # stdout carries the protocol itself, so every log line must go to stderr.
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    build_server().run()


if __name__ == "__main__":
    main()
