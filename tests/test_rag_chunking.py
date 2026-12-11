import pytest

from src.rag.chunking import chunk_article, pack_text, split_sections
from src.rag.documents import Article


def make_article(body, title="Sample"):
    return Article(
        article_id="cat/sample", title=title, category="taxes", source_name="Src",
        source_url="https://x.test", license_note="n", retrieved="", body=body,
    )


def test_sections_split_on_headings():
    body = "Intro text.\n\n## One\nFirst section.\n\n## Two\nSecond section."
    assert split_sections(body) == [(None, "Intro text."), ("One", "First section."), ("Two", "Second section.")]


def test_short_text_stays_in_one_chunk():
    assert pack_text("A short paragraph.", 800, 100) == ["A short paragraph."]


def test_chunks_respect_size_limit():
    paragraphs = [f"Paragraph {i}. " + "word " * 30 for i in range(20)]
    chunks = pack_text("\n\n".join(paragraphs), chunk_size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_no_paragraph_is_lost():
    paragraphs = [f"Unique paragraph number {i} " + "filler " * 20 for i in range(10)]
    joined = "\n\n".join(chunk for chunk in pack_text("\n\n".join(paragraphs), 400, 60))
    for p in paragraphs:
        assert p.strip() in joined


def test_neighbouring_chunks_overlap():
    paragraphs = [f"Paragraph {i} " + "alpha beta gamma " * 8 for i in range(6)]
    chunks = pack_text("\n\n".join(paragraphs), chunk_size=300, overlap=80)
    assert len(chunks) > 1
    for before, after in zip(chunks, chunks[1:]):
        assert before[-30:].split()[-1] in after  # the end of one chunk reappears at the start of the next


def test_very_long_paragraph_is_split_by_sentences():
    text = " ".join(f"Sentence number {i} is here." for i in range(100))
    chunks = pack_text(text, chunk_size=200, overlap=0)
    assert all(len(c) <= 200 for c in chunks)
    assert len(chunks) > 5


def test_giant_word_is_hard_split():
    chunks = pack_text("x" * 1000, chunk_size=300, overlap=0)
    assert all(len(c) <= 300 for c in chunks)


def test_chunks_carry_title_heading_and_metadata():
    article = make_article("## Costs\nExpense ratios matter.", title="What Is an ETF?")
    (chunk,) = chunk_article(article)
    assert chunk.text.startswith("What Is an ETF? > Costs")
    assert "Expense ratios matter." in chunk.text
    assert chunk.chunk_id == "cat/sample#0"
    assert chunk.metadata["category"] == "taxes"
    assert chunk.metadata["source_url"] == "https://x.test"
    assert all(isinstance(v, (str, int)) for v in chunk.metadata.values())


def test_chunk_ids_are_unique_and_sequential():
    body = "\n\n".join(f"## S{i}\n" + "word " * 200 for i in range(4))
    chunks = chunk_article(make_article(body), chunk_size=300, overlap=40)
    ids = [c.chunk_id for c in chunks]
    assert len(set(ids)) == len(ids)
    assert ids[0] == "cat/sample#0" and ids[-1] == f"cat/sample#{len(ids) - 1}"


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_article(make_article("text"), chunk_size=100, overlap=100)


def test_sources_section_is_not_indexed():
    body = "Intro about ETFs.\n\n## How it works\nAn ETF holds a basket.\n\n## Sources and further reading\n- [SEC](https://sec.gov)"
    chunks = chunk_article(make_article(body))
    joined = " ".join(c.text for c in chunks)
    assert "basket" in joined
    assert "Sources and further reading" not in joined
    assert "sec.gov" not in joined
