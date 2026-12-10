"""One place that builds the LLM client, so every agent shares the same settings."""

from langchain_openai import ChatOpenAI

from src.core.config import get_api_key, load_config


def get_llm() -> ChatOpenAI:
    cfg = load_config()["llm"]
    return ChatOpenAI(
        model=cfg["model"],
        temperature=cfg["temperature"],
        api_key=get_api_key("OPENAI_API_KEY"),
    )
