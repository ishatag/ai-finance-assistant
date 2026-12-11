import pytest

from src.rag.embeddings import HashingEmbedder
from src.rag.indexer import NoArticlesError, build_index
from src.rag.retriever import KnowledgeBase, format_context, unique_citations
from src.rag.store import InMemoryStore

CATEGORIES = ["investing_basics", "taxes", "planning_and_goals"]
# Small chunks so each short test sentence is its own chunk (the padding would otherwise dilute it).
CHUNK, OVERLAP = 200, 30


def write_article(folder, name, title, category, body, url=None):
    padding = " ".join(["filler"] * 100)  # articles must reach the minimum length
    url = url or f"https://example.gov/{name}"
    text = (
        f"---\ntitle: {title}\ncategory: {category}\nsource_name: Example Agency\n"
        f"source_url: {url}\nlicense_note: public domain\n---\n{body}\n\n{padding}\n"
    )
    (folder / f"{name}.md").write_text(text, encoding="utf-8")


@pytest.fixture
def kb_parts(tmp_path):
    write_article(tmp_path, "etf", "What Is an ETF", "investing_basics",
                  "An ETF is an exchange traded fund that holds a basket of stocks and trades on an exchange.")
    write_article(tmp_path, "gains", "Capital Gains", "taxes",
                  "Capital gains tax applies when you sell an investment for more than you paid.")
    write_article(tmp_path, "compound", "Compound Growth", "planning_and_goals",
                  "Compound growth means earning returns on your earlier returns over many years.")
    store, embedder = InMemoryStore(), HashingEmbedder()
    report = build_index(tmp_path, store=store, embedder=embedder, allowed_categories=CATEGORIES,
                         chunk_size=CHUNK, chunk_overlap=OVERLAP)
    kb = KnowledgeBase(store, embedder, top_k=3, min_score=0.1, allowed_categories=CATEGORIES)
    return tmp_path, store, embedder, kb, report


def test_index_report(kb_parts):
    _, store, _, _, report = kb_parts
    assert report.articles == 3
    assert report.chunks == store.count() >= 3
    assert report.by_category == {"investing_basics": 1, "taxes": 1, "planning_and_goals": 1}
    assert report.problems == []


def test_search_finds_the_right_article_first(kb_parts):
    *_, kb, _ = kb_parts
    hits = kb.search("what is an ETF")
    assert hits[0].article_id == "etf"
    assert hits[0].score > 0.3
    assert hits[0].source_url == "https://example.gov/etf"


def test_scores_are_sorted_best_first(kb_parts):
    *_, kb, _ = kb_parts
    scores = [h.score for h in kb.search("capital gains tax on selling investments")]
    assert scores == sorted(scores, reverse=True)


def test_category_filter_limits_results(kb_parts):
    *_, kb, _ = kb_parts
    hits = kb.search("investment", categories=["taxes"], min_score=-1.0)
    assert hits and all(h.category == "taxes" for h in hits)


def test_unrelated_question_returns_nothing_above_threshold(kb_parts):
    _, store, embedder, _, _ = kb_parts
    strict = KnowledgeBase(store, embedder, top_k=3, min_score=0.3)
    assert strict.search("best pizza recipe with mushrooms") == []


def test_k_limits_the_number_of_results(kb_parts):
    *_, kb, _ = kb_parts
    assert len(kb.search("investment", k=1, min_score=-1.0)) == 1


def test_empty_query_and_unknown_category_are_rejected(kb_parts):
    *_, kb, _ = kb_parts
    with pytest.raises(ValueError):
        kb.search("   ")
    with pytest.raises(ValueError, match="Unknown categories"):
        kb.search("etf", categories=["crypto"])


def test_rebuilding_the_index_is_idempotent(kb_parts):
    tmp_path, store, embedder, _, first = kb_parts
    second = build_index(tmp_path, store=store, embedder=embedder, allowed_categories=CATEGORIES,
                         chunk_size=CHUNK, chunk_overlap=OVERLAP)
    assert second.chunks == first.chunks
    assert store.count() == first.chunks  # not doubled


def test_bad_articles_are_reported_but_good_ones_still_indexed(tmp_path):
    write_article(tmp_path, "ok", "Fine", "taxes", "Valid content about taxes.")
    write_article(tmp_path, "bad", "Broken", "not_a_category", "Content.")
    store = InMemoryStore()
    report = build_index(tmp_path, store=store, embedder=HashingEmbedder(), allowed_categories=CATEGORIES)
    assert report.articles == 1
    assert len(report.problems) == 1 and "bad.md" in report.problems[0]


def test_empty_folder_does_not_wipe_existing_index(tmp_path):
    store, embedder = InMemoryStore(), HashingEmbedder()
    store.add(["keep#0"], ["existing"], [embedder.embed_query("existing")], [{"category": "taxes"}])
    with pytest.raises(NoArticlesError):
        build_index(tmp_path, store=store, embedder=embedder)
    assert store.count() == 1


def test_format_context_numbers_sources_and_citations_dedupe(kb_parts):
    *_, kb, _ = kb_parts
    hits = kb.search("investment", k=3, min_score=-1.0)
    context = format_context(hits)
    assert context.startswith("[1] ")
    assert "[2] " in context
    citations = unique_citations(hits + hits)  # duplicates collapse to one entry per article
    assert len(citations) == len({h.article_id for h in hits})
    assert {"title", "source_name", "source_url", "category"} <= citations[0].keys()
