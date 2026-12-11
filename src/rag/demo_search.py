"""Phase 2 checkpoint: ask the knowledge base a question.

    python -m src.rag.demo_search "what is an ETF"
    python -m src.rag.demo_search "capital gains" --category taxes
    python -m src.rag.demo_search "best pizza recipe"        # should find nothing relevant

Scores are cosine similarity. The threshold (min_score in config.yaml) is a guess you should tune:
run a few on-topic and off-topic questions and look at the numbers.
"""

import argparse
import sys

from src.core.config import load_config
from src.rag.factory import build_knowledge_base
from src.rag.retriever import unique_citations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--category", action="append", help="limit to a category (repeatable)")
    parser.add_argument("-k", type=int, default=None, help="how many passages to return")
    args = parser.parse_args(argv)

    config = load_config()
    threshold = config["rag"]["min_score"]
    kb = build_knowledge_base(config)

    # Ask for everything first (min_score=-1) so we can show the real scores, then apply the threshold.
    candidates = kb.search(args.query, k=args.k, categories=args.category, min_score=-1.0)
    relevant = [h for h in candidates if h.score >= threshold]

    if not relevant:
        best = f"{candidates[0].score:.2f}" if candidates else "n/a"
        print(f"No relevant source found (best score {best}, threshold {threshold}).")
        print("A grounded assistant would say: \"I don't have a source for that.\"")
        return 0

    for rank, hit in enumerate(relevant, start=1):
        preview = hit.text.replace("\n", " ")[:220]
        print(f"[{rank}] score {hit.score:.2f}  {hit.title}  ({hit.category})")
        print(f"    {preview}...")
    print("\nSources:")
    for c in unique_citations(relevant):
        url = "" if c["source_url"].lower() == "n/a" else f" - {c['source_url']}"
        print(f"  - {c['title']} ({c['source_name']}){url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
