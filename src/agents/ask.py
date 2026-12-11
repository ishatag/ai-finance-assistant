"""Phase 3 checkpoint: ask the Finance Q&A agent a question from the command line.

    python -m src.agents.ask "How does a Roth IRA work?"
    python -m src.agents.ask "What is a capital gain?" --category taxes
    python -m src.agents.ask "best pizza recipe"      # should refuse: no source
"""

import argparse
import sys

from src.agents.finance_qa import FinanceQAAgent
from src.core.llm import get_llm
from src.rag.factory import get_knowledge_base


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--category", action="append", help="limit to a category (repeatable)")
    args = parser.parse_args(argv)

    agent = FinanceQAAgent(get_knowledge_base(), get_llm())
    result = agent.answer(args.question, categories=args.category)
    print(result.render())
    if result.top_score is not None:
        print(f"\n[debug] grounded={result.grounded}  best_score={result.top_score:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
