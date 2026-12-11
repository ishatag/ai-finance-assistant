from types import SimpleNamespace

import pytest

from src.agents.finance_qa import SYSTEM_PROMPT, FinanceQAAgent, cited_sources
from src.core.guardrails import DISCLAIMER, LLM_UNAVAILABLE_MESSAGE, NO_SOURCE_MESSAGE
from src.rag.embeddings import HashingEmbedder
from src.rag.indexer import build_index
from src.rag.retriever import Hit, KnowledgeBase
from src.rag.store import InMemoryStore

CATEGORIES = ["investing_basics", "taxes"]


class FakeLLM:
    """Stands in for ChatOpenAI: records what it was sent and returns a canned reply."""

    def __init__(self, reply="An ETF holds a basket of investments [1]."):
        self.reply, self.calls = reply, []

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=self.reply)


class BrokenLLM:
    def invoke(self, messages):
        raise RuntimeError("401 invalid api key sk-SECRET")


def write_article(folder, name, title, category, body):
    padding = " ".join(["filler"] * 100)
    (folder / f"{name}.md").write_text(
        f"---\ntitle: {title}\ncategory: {category}\nsource_name: Example Agency\n"
        f"source_url: https://example.gov/{name}\nlicense_note: public domain\n---\n{body}\n\n{padding}\n",
        encoding="utf-8",
    )


@pytest.fixture
def kb(tmp_path):
    write_article(tmp_path, "etf", "What Is an ETF", "investing_basics",
                  "An ETF is an exchange traded fund that holds a basket of stocks and trades on an exchange.")
    write_article(tmp_path, "gains", "Capital Gains", "taxes",
                  "Capital gains tax applies when you sell an investment for more than you paid.")
    store, embedder = InMemoryStore(), HashingEmbedder()
    build_index(tmp_path, store=store, embedder=embedder, allowed_categories=CATEGORIES,
                chunk_size=200, chunk_overlap=30)
    return KnowledgeBase(store, embedder, top_k=3, min_score=0.3, allowed_categories=CATEGORIES)


def test_grounded_answer_has_sources_and_disclaimer(kb):
    llm = FakeLLM()
    result = FinanceQAAgent(kb, llm).answer("what is an ETF")
    assert result.grounded is True
    assert "basket" in result.answer
    assert result.sources[0]["title"] == "What Is an ETF"
    assert result.disclaimer == DISCLAIMER
    assert DISCLAIMER in result.render()
    assert "https://example.gov/etf" in result.render()


def test_prompt_contains_sources_and_rules(kb):
    llm = FakeLLM()
    FinanceQAAgent(kb, llm).answer("what is an ETF")
    system, human = llm.calls[0]
    assert "ONLY from the numbered SOURCES" in system.content
    assert "[1] What Is an ETF" in system.content
    assert human.content == "what is an ETF"


def test_no_relevant_source_refuses_without_calling_llm(kb):
    llm = FakeLLM()
    result = FinanceQAAgent(kb, llm).answer("zebra quantum volcano pizza")
    assert result.answer == NO_SOURCE_MESSAGE
    assert result.grounded is False and result.sources == []
    assert llm.calls == []  # the grounding gate saved an LLM call and prevented a guess


def test_empty_question_is_handled(kb):
    llm = FakeLLM()
    result = FinanceQAAgent(kb, llm).answer("   ")
    assert "finance question" in result.answer
    assert llm.calls == []


def test_llm_failure_is_friendly_and_leaks_nothing(kb):
    result = FinanceQAAgent(kb, BrokenLLM()).answer("what is an ETF")
    assert result.answer == LLM_UNAVAILABLE_MESSAGE
    assert result.grounded is False
    assert "SECRET" not in result.render() and "401" not in result.render()
    assert result.sources  # the user still sees where to read


def test_category_filter_is_passed_to_search(kb):
    result = FinanceQAAgent(kb, FakeLLM("Capital gains are taxed [1].")).answer(
        "what is an ETF", categories=["taxes"])
    assert all(s["category"] == "taxes" for s in result.sources)


def hit(article_id):
    return Hit(text="t", score=0.9, article_id=article_id, title=article_id.upper(),
               category="taxes", source_name="S", source_url=f"https://x/{article_id}", chunk_index=0)


def test_cited_sources_keeps_only_cited_ones():
    hits = [hit("a"), hit("b"), hit("c")]
    assert [s["title"] for s in cited_sources("Fact one [2].", hits)] == ["B"]


def test_cited_sources_falls_back_when_no_valid_citation():
    hits = [hit("a"), hit("b")]
    assert len(cited_sources("No markers here.", hits)) == 2
    assert len(cited_sources("Bad marker [9].", hits)) == 2


def test_cited_sources_dedupes_chunks_of_same_article():
    hits = [hit("a"), hit("a"), hit("b")]
    assert [s["title"] for s in cited_sources("x [1] y [2]", hits)] == ["A"]


def test_system_prompt_forbids_advice():
    assert "do not advise" in SYSTEM_PROMPT
    assert "Never tell the user what to buy, sell or hold" in SYSTEM_PROMPT


def test_model_refusal_drops_sources_and_is_not_grounded(kb):
    result = FinanceQAAgent(kb, FakeLLM("I don't have a source for that.")).answer("what is an ETF")
    assert result.answer == NO_SOURCE_MESSAGE
    assert result.grounded is False and result.sources == []


def test_curly_apostrophe_refusal_is_also_detected(kb):
    result = FinanceQAAgent(kb, FakeLLM("I don’t have a source for that.")).answer("what is an ETF")
    assert result.grounded is False and result.sources == []


def test_partial_answer_that_mentions_a_gap_keeps_its_sources(kb):
    long_reply = ("An ETF holds a basket of investments and trades on an exchange [1]. " * 3
                  + "I don't have a source for the fund's fees.")
    result = FinanceQAAgent(kb, FakeLLM(long_reply)).answer("what is an ETF")
    assert result.grounded is True and result.sources
