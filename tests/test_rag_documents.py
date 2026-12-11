import pytest

from src.rag.documents import ArticleFormatError, load_articles, parse_article

CATEGORIES = ["investing_basics", "taxes"]
BODY = " ".join(["word"] * 120)


def make_text(**overrides):
    fields = {
        "title": "Test Article",
        "category": "taxes",
        "source_name": "IRS",
        "source_url": "https://www.irs.gov/example",
        "license_note": "U.S. government work",
        "retrieved": "2026-12-10",
    }
    fields.update(overrides)
    front = "\n".join(f"{k}: {v}" for k, v in fields.items() if v is not None)
    return f"---\n{front}\n---\n{BODY}\n"


def parse(text, **kw):
    return parse_article(text, article_id="taxes/test", allowed_categories=CATEGORIES, **kw)


def test_valid_article_parses():
    article = parse(make_text())
    assert article.title == "Test Article"
    assert article.category == "taxes"
    assert article.retrieved == "2026-12-10"  # YAML turns this into a date; we keep it as text
    assert article.word_count == 120


def test_windows_line_endings_and_bom_are_handled():
    text = "﻿" + make_text().replace("\n", "\r\n")
    assert parse(text).title == "Test Article"


def test_missing_front_matter():
    with pytest.raises(ArticleFormatError, match="front matter"):
        parse(BODY)


def test_missing_required_field_is_named():
    with pytest.raises(ArticleFormatError, match="license_note"):
        parse(make_text(license_note=None))


def test_unknown_category_lists_allowed_ones():
    with pytest.raises(ArticleFormatError, match="unknown category 'crypto'"):
        parse(make_text(category="crypto"))


def test_unfinished_template_url_is_rejected():
    with pytest.raises(ArticleFormatError, match="source_url"):
        parse(make_text(source_url="https://www.irs.gov/...full page address here..."))


def test_na_url_only_allowed_for_original_articles():
    parse(make_text(source_url="n/a", source_name="Original (sample)"))
    with pytest.raises(ArticleFormatError, match="Original"):
        parse(make_text(source_url="n/a", source_name="IRS"))


def test_short_article_is_rejected():
    with pytest.raises(ArticleFormatError, match="too short"):
        parse_article(make_text().replace(BODY, "tiny"), article_id="x", min_words=100)


def test_colon_in_title_without_quotes_gives_helpful_error():
    with pytest.raises(ArticleFormatError, match="valid YAML"):
        parse(make_text(title="Taxes: the basics: part 2"))


def test_load_articles_collects_good_files_and_reports_bad_ones(tmp_path):
    (tmp_path / "taxes").mkdir()
    (tmp_path / "taxes" / "good.md").write_text(make_text(), encoding="utf-8")
    (tmp_path / "taxes" / "bad.md").write_text(make_text(category="nope"), encoding="utf-8")
    (tmp_path / "README.md").write_text("notes, not an article", encoding="utf-8")
    (tmp_path / "_template.md").write_text("skip me", encoding="utf-8")

    result = load_articles(tmp_path, allowed_categories=CATEGORIES)
    assert [a.article_id for a in result.articles] == ["taxes/good"]
    assert len(result.problems) == 1 and "taxes/bad.md" in result.problems[0]


def test_duplicate_source_url_is_flagged(tmp_path):
    (tmp_path / "a.md").write_text(make_text(), encoding="utf-8")
    (tmp_path / "b.md").write_text(make_text(title="Same page again"), encoding="utf-8")
    result = load_articles(tmp_path, allowed_categories=CATEGORIES)
    assert len(result.articles) == 1
    assert "duplicate" in result.problems[0]


def test_original_articles_may_share_a_reference_url(tmp_path):
    for name, title in (("a.md", "First summary"), ("b.md", "Second summary")):
        (tmp_path / name).write_text(make_text(title=title, source_name="Original (written for this project)"),
                                     encoding="utf-8")
    result = load_articles(tmp_path, allowed_categories=CATEGORIES)
    assert len(result.articles) == 2 and not result.problems


def test_missing_folder_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_articles(tmp_path / "nope")
