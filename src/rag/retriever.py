"""Step 5 of RAG: search. Question in -> the best passages out, each with its source.

Grounding rule (used by every agent later): if search returns NOTHING above the score threshold,
the agent must say "I don't have a source for that" instead of guessing.
"""

from dataclasses import dataclass

from src.rag.embeddings import Embedder
from src.rag.store import VectorStore, cosine


@dataclass(frozen=True)
class Hit:
    text: str
    score: float  # cosine similarity: higher = closer in meaning
    article_id: str
    title: str
    category: str
    source_name: str
    source_url: str
    chunk_index: int

    @property
    def citation(self) -> str:
        url = "" if self.source_url.lower() == "n/a" else f" - {self.source_url}"
        return f"{self.title} ({self.source_name}){url}"


class KnowledgeBase:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        *,
        top_k: int = 4,
        min_score: float = 0.25,
        allowed_categories: list[str] | None = None,
    ):
        self._store = store
        self._embedder = embedder
        self._top_k = top_k
        self._min_score = min_score
        self._allowed = allowed_categories

    def search(
        self,
        query: str,
        *,
        k: int | None = None,
        categories: list[str] | None = None,
        min_score: float | None = None,
    ) -> list[Hit]:
        if not query or not query.strip():
            raise ValueError("Search query is empty.")
        if categories and self._allowed:
            unknown = [c for c in categories if c not in self._allowed]
            if unknown:
                raise ValueError(f"Unknown categories: {unknown}. Allowed: {self._allowed}")

        threshold = self._min_score if min_score is None else min_score
        query_embedding = self._embedder.embed_query(query)
        raw_hits = self._store.query(query_embedding, k or self._top_k, categories)

        hits = []
        for raw in raw_hits:
            # Score here (not inside the database) so it always means cosine similarity.
            score = cosine(query_embedding, raw.embedding)
            if score < threshold:
                continue
            meta = raw.metadata
            hits.append(
                Hit(
                    text=raw.text,
                    score=score,
                    article_id=str(meta.get("article_id", "")),
                    title=str(meta.get("title", "")),
                    category=str(meta.get("category", "")),
                    source_name=str(meta.get("source_name", "")),
                    source_url=str(meta.get("source_url", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                )
            )
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits


def format_context(hits: list[Hit]) -> str:
    """Numbered passages for the LLM prompt: 'answer ONLY from these and cite them as [1], [2]...'"""
    return "\n\n".join(f"[{i}] {hit.citation}\n{hit.text}" for i, hit in enumerate(hits, start=1))


def unique_citations(hits: list[Hit]) -> list[dict]:
    """One entry per article (several chunks of the same article collapse into one source)."""
    seen: set[str] = set()
    out = []
    for hit in hits:
        if hit.article_id in seen:
            continue
        seen.add(hit.article_id)
        out.append(
            {
                "title": hit.title,
                "source_name": hit.source_name,
                "source_url": hit.source_url,
                "category": hit.category,
            }
        )
    return out
