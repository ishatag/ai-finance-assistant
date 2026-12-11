"""Runs only where chromadb is installed (your PC). Uses tiny hand-made vectors, so no API key is needed."""

import pytest

pytest.importorskip("chromadb")

from src.rag.store import ChromaStore  # noqa: E402


@pytest.fixture
def store(tmp_path):
    s = ChromaStore(str(tmp_path / "chroma"), "test_collection")
    s.add(
        ids=["a#0", "b#0"],
        documents=["about etfs", "about taxes"],
        embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        metadatas=[{"category": "investing_basics", "chunk_index": 0}, {"category": "taxes", "chunk_index": 0}],
    )
    return s


def test_nearest_vector_comes_first(store):
    hits = store.query([0.9, 0.1, 0.0], k=2)
    assert [h.id for h in hits] == ["a#0", "b#0"]
    assert hits[0].text == "about etfs"
    assert hits[0].metadata["category"] == "investing_basics"
    assert len(hits[0].embedding) == 3


def test_category_filter(store):
    hits = store.query([0.9, 0.1, 0.0], k=5, categories=["taxes"])
    assert [h.id for h in hits] == ["b#0"]


def test_k_larger_than_collection_is_fine(store):
    assert len(store.query([1.0, 0.0, 0.0], k=50)) == 2


def test_reset_empties_the_collection(store):
    assert store.count() == 2
    store.reset()
    assert store.count() == 0
    assert store.query([1.0, 0.0, 0.0], k=3) == []
