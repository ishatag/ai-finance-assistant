"""Step 4 of RAG: the vector store. It keeps (text, embedding, metadata) and answers
"which stored passages are closest in meaning to this query embedding?"

Two implementations of the same small interface:
  - ChromaStore   : the real, persistent vector database (Chroma)
  - InMemoryStore : a tiny pure-Python version, used by tests and handy for learning
"""

import math
from dataclasses import dataclass
from typing import Protocol


@dataclass
class RawHit:
    id: str
    text: str
    metadata: dict
    embedding: list[float]


class VectorStore(Protocol):
    def reset(self) -> None: ...
    def add(self, ids: list[str], documents: list[str], embeddings: list[list[float]], metadatas: list[dict]) -> None: ...
    def query(self, embedding: list[float], k: int, categories: list[str] | None = None) -> list[RawHit]: ...
    def count(self) -> int: ...


def cosine(a: list[float], b: list[float]) -> float:
    """Similarity of two embeddings: 1.0 = same direction (same meaning), ~0 = unrelated."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return 0.0 if norm_a == 0 or norm_b == 0 else dot / (norm_a * norm_b)


class InMemoryStore:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._rows: dict[str, RawHit] = {}

    def add(self, ids, documents, embeddings, metadatas) -> None:
        for id_, doc, emb, meta in zip(ids, documents, embeddings, metadatas):
            if id_ in self._rows:
                raise ValueError(f"duplicate id {id_}")
            self._rows[id_] = RawHit(id_, doc, dict(meta), list(emb))

    def query(self, embedding, k, categories=None) -> list[RawHit]:
        rows = [r for r in self._rows.values() if not categories or r.metadata.get("category") in categories]
        rows.sort(key=lambda r: cosine(embedding, r.embedding), reverse=True)
        return rows[:k]

    def count(self) -> int:
        return len(self._rows)


class ChromaStore:
    """Persistent vector database. Data lives in a folder on disk (persist_dir) and survives restarts."""

    def __init__(self, persist_dir: str, collection_name: str):
        import chromadb  # imported here so tests and tools that don't need Chroma still work

        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._name = collection_name
        self._collection = self._open()

    def _open(self):
        return self._client.get_or_create_collection(name=self._name, metadata={"hnsw:space": "cosine"})

    def reset(self) -> None:
        """Delete and recreate the collection, so rebuilding the index is always safe to repeat."""
        try:
            self._client.delete_collection(self._name)
        except Exception:  # collection did not exist yet (the exception type differs between versions)
            pass
        self._collection = self._open()

    def add(self, ids, documents, embeddings, metadatas) -> None:
        step = 500
        for i in range(0, len(ids), step):
            self._collection.add(
                ids=ids[i:i + step],
                documents=documents[i:i + step],
                embeddings=embeddings[i:i + step],
                metadatas=metadatas[i:i + step],
            )

    def query(self, embedding, k, categories=None) -> list[RawHit]:
        total = self._collection.count()
        if total == 0:
            return []
        where = {"category": {"$in": list(categories)}} if categories else None
        result = self._collection.query(
            query_embeddings=[list(embedding)],
            n_results=min(k, total),
            where=where,
            include=["documents", "metadatas", "embeddings"],
        )
        return [
            RawHit(id_, doc, dict(meta), [float(x) for x in emb])
            for id_, doc, meta, emb in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["embeddings"][0]
            )
        ]

    def count(self) -> int:
        return self._collection.count()
