"""Wires the RAG pieces together from config.yaml. Everything else just calls get_knowledge_base()."""

from functools import lru_cache
from pathlib import Path

from src.core.config import PROJECT_ROOT, get_api_key, load_config
from src.rag.embeddings import Embedder
from src.rag.retriever import KnowledgeBase
from src.rag.store import ChromaStore


def resolve_path(value: str):
    """Paths in config.yaml are relative to the project root, wherever you run Python from."""
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def build_embedder(config: dict) -> Embedder:
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=config["embeddings"]["model"], api_key=get_api_key("OPENAI_API_KEY"))


def build_store(config: dict) -> ChromaStore:
    rag = config["rag"]
    return ChromaStore(str(resolve_path(rag["persist_dir"])), rag["collection_name"])


def build_knowledge_base(config: dict | None = None) -> KnowledgeBase:
    config = config or load_config()
    rag = config["rag"]
    return KnowledgeBase(
        build_store(config),
        build_embedder(config),
        top_k=rag["top_k"],
        min_score=rag["min_score"],
        allowed_categories=rag["categories"],
    )


@lru_cache(maxsize=1)
def get_knowledge_base() -> KnowledgeBase:
    """One shared knowledge base for the whole app."""
    return build_knowledge_base()
