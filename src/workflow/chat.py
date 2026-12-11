"""Phase 4 checkpoint: chat with the whole workflow in the terminal.

    python -m src.workflow.chat
    python -m src.workflow.chat --portfolio portfolio.sample.json

Type a question; type  quit  to leave. The line "[routed to: ...]" shows which agents the router
picked, which is the easiest way to see the router working.
"""

import argparse
import sys

from src.core.portfolio import PortfolioError, PortfolioStore, load_portfolio
from src.utils.logs import quiet_third_party_logs
from src.workflow.assistant import build_assistant


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--portfolio", help="a .json or .csv file of your holdings (symbol, shares, cost_basis_per_share)")
    args = parser.parse_args(argv)
    quiet_third_party_logs()

    store = PortfolioStore()
    if args.portfolio:
        try:
            store.set(load_portfolio(args.portfolio))
        except PortfolioError as exc:
            print(f"Could not load the portfolio: {exc}")
            return 1
        print(f"Loaded {len(store.get())} holding(s) from {args.portfolio}.")

    assistant = build_assistant(portfolio_store=store)
    history: list[dict] = []
    print("AI Finance Assistant (education, not advice). Type 'quit' to exit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"quit", "exit", "q"}:
            return 0
        if not question:
            continue
        answer = assistant.ask(question, history)
        print(f"\n[routed to: {', '.join(answer.routed_to) or 'none'}]\n")
        print(answer.render() + "\n")
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer.text}]


if __name__ == "__main__":
    sys.exit(main())
