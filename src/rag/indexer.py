"""Build (or rebuild) the search index from the article files.

Rebuilding is IDEMPOTENT: it wipes the collection first, so running it twice gives the same result
(not doubled data). That is the same idea you met earlier as "idempotent creation".
"""

from dataclasses import dataclass, field

from src.rag.chunking import chunk_article
from src.rag.documents import load_articles
from src.rag.embeddings import Embedder
from src.rag.store import VectorStore


class NoArticlesError(RuntimeError):
    pass


@dataclass
class IndexReport:
    articles: int
    chunks: int
    approx_tokens: int
    by_category: dict[str, int]
    problems: list[str] = field(default_factory=list)


def build_index(
    articles_dir,
    *,
    store: VectorStore,
    embedder: Embedder,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    allowed_categories: list[str] | None = None,
    min_words: int = 100,
    batch_size: int = 100,
) -> IndexReport:
    loaded = load_articles(articles_dir, allowed_categories=allowed_categories, min_words=min_words)
    if not loaded.articles:
        # Never wipe a working index just because the article folder is empty or broken.
        raise NoArticlesError(
            "No valid articles found, so the existing index was left untouched. "
            "Run 'python -m src.rag.validate_articles' to see what is wrong."
        )

    chunks = [c for article in loaded.articles for c in chunk_article(article, chunk_size, chunk_overlap)]

    store.reset()
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        texts = [c.text for c in batch]
        store.add(
            ids=[c.chunk_id for c in batch],
            documents=texts,
            embeddings=embedder.embed_documents(texts),
            metadatas=[c.metadata for c in batch],
        )

    by_category: dict[str, int] = {}
    for article in loaded.articles:
        by_category[article.category] = by_category.get(article.category, 0) + 1

    return IndexReport(
        articles=len(loaded.articles),
        chunks=len(chunks),
        approx_tokens=sum(len(c.text) for c in chunks) // 4,  # rough rule: 1 token is about 4 characters
        by_category=by_category,
        problems=loaded.problems,
    )
