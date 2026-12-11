"""Build the search index from your articles. Needs OPENAI_API_KEY (embeddings cost very little).

    python -m src.rag.build_index
"""

import sys

from src.core.config import load_config
from src.rag.factory import build_embedder, build_store, resolve_path
from src.rag.indexer import NoArticlesError, build_index


def main() -> int:
    config = load_config()
    rag = config["rag"]

    try:
        report = build_index(
            resolve_path(rag["articles_dir"]),
            store=build_store(config),
            embedder=build_embedder(config),
            chunk_size=rag["chunk_size"],
            chunk_overlap=rag["chunk_overlap"],
            allowed_categories=rag["categories"],
            min_words=rag["min_article_words"],
        )
    except NoArticlesError as exc:
        print(f"ERROR: {exc}")
        return 1

    print(f"Indexed {report.articles} articles as {report.chunks} chunks (about {report.approx_tokens:,} tokens embedded).")
    for category, n in report.by_category.items():
        print(f"  {category:<26} {n:>3}")
    if report.problems:
        print(f"\nSkipped {len(report.problems)} file(s) with problems:")
        for problem in report.problems:
            print(f"  - {problem}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
