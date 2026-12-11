"""Check your article collection. Needs no API key and costs nothing. Run it often while collecting.

    python -m src.rag.validate_articles
"""

import sys

from src.core.config import load_config
from src.rag.documents import load_articles
from src.rag.factory import resolve_path


def main() -> int:
    config = load_config()
    rag = config["rag"]
    folder = resolve_path(rag["articles_dir"])
    low, high = rag["target_articles"]

    result = load_articles(folder, allowed_categories=rag["categories"], min_words=rag["min_article_words"])
    total = len(result.articles)

    print(f"Articles folder: {folder}")
    print(f"Valid articles:  {total}   (assignment target: {low}-{high})")
    print(f"Total words:     {sum(a.word_count for a in result.articles):,}\n")

    counts = {c: 0 for c in rag["categories"]}
    for article in result.articles:
        counts[article.category] += 1
    print("By category:")
    for category, n in counts.items():
        print(f"  {category:<26} {n:>3}")

    if total < low:
        print(f"\nYou still need at least {low - total} more valid articles.")
    elif total > high:
        print(f"\nYou have {total - high} more than the target maximum. That is fine, but check quality over quantity.")

    if result.problems:
        print(f"\nProblems ({len(result.problems)}). These files are NOT included:")
        for problem in result.problems:
            print(f"  - {problem}")
        return 1
    print("\nNo problems found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
