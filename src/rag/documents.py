"""Step 1 of RAG: read article files and check they are complete BEFORE we spend money embedding them.

Each article is a Markdown file that starts with a small "front matter" block:

    ---
    title: What Is an ETF?
    category: investing_basics
    source_name: Investor.gov (U.S. SEC)
    source_url: https://...
    license_note: U.S. government work, attribution given
    retrieved: 2026-12-10
    ---
    The article text starts here...

The front matter is what makes citations possible: every answer can say exactly where it came from.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

REQUIRED_FIELDS = ("title", "category", "source_name", "license_note")

# Front matter = text between the first two "---" lines. Everything after is the article body.
_FRONT_MATTER = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n(.*))?\Z", re.DOTALL)


class ArticleFormatError(ValueError):
    """An article file is incomplete or malformed. The message says how to fix it."""


@dataclass(frozen=True)
class Article:
    article_id: str  # stable ID from the file path, e.g. "taxes/capital-gains"
    title: str
    category: str
    source_name: str
    source_url: str
    license_note: str
    retrieved: str
    body: str

    @property
    def word_count(self) -> int:
        return len(self.body.split())


@dataclass
class LoadResult:
    articles: list[Article]
    problems: list[str]  # one readable line per file that was skipped


def parse_article(
    text: str,
    *,
    article_id: str,
    allowed_categories: list[str] | None = None,
    min_words: int = 100,
) -> Article:
    # Windows editors save with \r\n and sometimes a BOM; normalise so parsing is predictable.
    text = text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")

    match = _FRONT_MATTER.match(text)
    if not match:
        raise ArticleFormatError("missing front matter (a block between two '---' lines at the very top)")

    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as exc:
        raise ArticleFormatError(
            f"front matter is not valid YAML ({type(exc).__name__}). "
            "Tip: put quotes around any value that contains a colon"
        ) from exc
    if not isinstance(meta, dict):
        raise ArticleFormatError("front matter must be 'key: value' lines")

    missing = [f for f in REQUIRED_FIELDS if not str(meta.get(f) or "").strip()]
    if missing:
        raise ArticleFormatError("missing required field(s): " + ", ".join(missing))

    category = str(meta["category"]).strip()
    if allowed_categories and category not in allowed_categories:
        raise ArticleFormatError(f"unknown category '{category}'. Allowed: {', '.join(allowed_categories)}")

    source_name = str(meta["source_name"]).strip()
    source_url = str(meta.get("source_url") or "").strip()
    if source_url.lower() == "n/a":
        if not source_name.lower().startswith("original"):
            raise ArticleFormatError("source_url is 'n/a' but source_name does not start with 'Original'. "
                                     "Real articles need the full page URL")
    elif not re.match(r"^https?://\S+$", source_url):
        raise ArticleFormatError("source_url must be the full page address starting with http:// or https://")

    body = (match.group(2) or "").strip()
    words = len(body.split())
    if words < min_words:
        raise ArticleFormatError(f"article body is too short ({words} words; minimum {min_words})")

    return Article(
        article_id=article_id,
        title=str(meta["title"]).strip(),
        category=category,
        source_name=source_name,
        source_url=source_url,
        license_note=str(meta["license_note"]).strip(),
        retrieved=str(meta.get("retrieved") or "").strip(),
        body=body,
    )


def load_articles(
    root: str | Path,
    *,
    allowed_categories: list[str] | None = None,
    min_words: int = 100,
) -> LoadResult:
    """Load every .md/.txt article under `root`. Bad files are reported, never fatal."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Articles folder not found: {root}")

    articles: list[Article] = []
    problems: list[str] = []
    seen_urls: dict[str, str] = {}

    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt"})
    for path in files:
        if path.name.lower() == "readme.md" or path.name.startswith("_"):
            continue  # notes and templates, not articles
        rel = path.relative_to(root)
        article_id = rel.with_suffix("").as_posix()

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            problems.append(f"{rel.as_posix()}: not UTF-8 text. Re-save the file as UTF-8")
            continue

        try:
            article = parse_article(
                text, article_id=article_id, allowed_categories=allowed_categories, min_words=min_words
            )
        except ArticleFormatError as exc:
            problems.append(f"{rel.as_posix()}: {exc}")
            continue

        # Duplicate check guards against pasting the same outside page twice.
        # "Original" articles are our own summaries, so several may cite one official page.
        url_key = article.source_url.lower().rstrip("/")
        is_original = article.source_name.lower().startswith("original")
        if url_key != "n/a" and not is_original:
            if url_key in seen_urls:
                problems.append(f"{rel.as_posix()}: duplicate of {seen_urls[url_key]} (same source_url)")
                continue
            seen_urls[url_key] = rel.as_posix()

        articles.append(article)

    return LoadResult(articles=articles, problems=problems)
