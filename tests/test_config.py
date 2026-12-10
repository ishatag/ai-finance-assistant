import pytest

from src.core.config import get_api_key, load_config


def test_config_has_llm_settings():
    cfg = load_config()
    assert cfg["llm"]["model"]
    assert 0 <= cfg["llm"]["temperature"] <= 1


def test_missing_api_key_gives_clear_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        get_api_key("OPENAI_API_KEY")


def test_api_key_is_returned_when_set(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert get_api_key("OPENAI_API_KEY") == "sk-test"
