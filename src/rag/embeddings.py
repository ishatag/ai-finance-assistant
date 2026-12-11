"""Step 3 of RAG: turn text into numbers ("embeddings") so we can search by MEANING.

Two interchangeable embedders share the same two methods:
  - the real one (OpenAI, built in factory.py)
  - HashingEmbedder: a free, offline stand-in used in tests. It only matches shared words, but it is
    deterministic, which is exactly what a test needs.
"""

import math
import re
import zlib
from typing import Protocol


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


_STOPWORDS = {"a", "an", "the", "is", "are", "of", "to", "and", "in", "on", "for", "what", "how", "it", "do", "does"}


class HashingEmbedder:
    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if word in _STOPWORDS:
                continue
            vector[zlib.crc32(word.encode()) % self.dim] += 1.0  # crc32: same result on every run
        norm = math.sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector] if norm else vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]
