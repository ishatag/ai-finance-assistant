"""Fetch a web page and save a DRAFT article file for the knowledge base.

Usage (PowerShell, from the project folder):
    python -m src.rag.fetch_article URL --category taxes --source "Internal Revenue Service (IRS)"

What it does:   download page -> keep headings/paragraphs/lists -> drop menus, footers, scripts
                -> write knowledge_base/articles/<category>/<slug>.md with front matter.
What YOU do:    open the file, read it, fix leftovers, check the site's copyright policy and
                put it in license_note, then run `python -m src.rag.validate_articles`.

It fetches ONE page you name. No crawling, no bulk download.
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

SKIP_TAGS = {"script", "style", "nav", "footer", "header", "aside", "form", "noscript",
             "svg", "button", "iframe", "select", "dialog"}
HEADINGS = {"h1": "# ", "h2": "## ", "h3": "### ", "h4": "#### "}
USER_AGENT = "FinanceAssistantStudentProject/1.0 (educational use; single page fetch)"


class _Extractor(HTMLParser):
    """Collects readable text from <main> or <article> if present, else the whole <body>."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self._in_title = False
        self._skip_depth = 0
        self._main_depth = 0
        self.has_main = False
        self._buf: list[str] = []
        self._prefix = ""
        self._block_tag: str | None = None
        self.blocks_all: list[str] = []
        self.blocks_main: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        if self._skip_depth or tag in SKIP_TAGS:
            if tag in SKIP_TAGS:
                self._skip_depth += 1
            return
        if tag in ("main", "article"):
            self.has_main = True
            self._main_depth += 1
        if tag in HEADINGS or tag in ("p", "li"):
            self._flush()
            self._block_tag = tag
            self._prefix = HEADINGS.get(tag, "- " if tag == "li" else "")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if tag in ("main", "article") and self._main_depth:
            self._flush()
            self._main_depth -= 1
        if tag == self._block_tag:
            self._flush()

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        if self._skip_depth or self._block_tag is None:
            return
        self._buf.append(data)

    def _flush(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
        self._buf = []
        if text and self._block_tag:
            block = self._prefix + text
            self.blocks_all.append(block)
            if self._main_depth:
                self.blocks_main.append(block)
        self._block_tag = None
        self._prefix = ""


def extract_markdown(html: str) -> tuple[str, str]:
    """Return (page_title, markdown_body). Pure function, easy to test."""
    parser = _Extractor()
    parser.feed(html)
    parser._flush()
    blocks = parser.blocks_main if parser.blocks_main else parser.blocks_all
    title = re.sub(r"\s+", " ", parser.title).strip()
    first_h1 = next((b[2:] for b in blocks if b.startswith("# ")), "")
    body_blocks = [b for b in blocks if not b.startswith("# ")]
    body = "\n\n".join(body_blocks)
    return (first_h1 or title), body


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:60] or "article"


def build_draft(title: str, body: str, *, category: str, source_name: str,
                source_url: str, license_note: str) -> str:
    front = (
        "---\n"
        f"title: {title}\n"
        f"category: {category}\n"
        f"source_name: {source_name}\n"
        f"source_url: {source_url}\n"
        f"license_note: {license_note}\n"
        f"retrieved: {date.today().isoformat()}\n"
        "---\n"
    )
    return front + body + "\n"


def fetch_html(url: str, timeout: float = 20.0) -> str:
    import requests  # already in requirements.txt

    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    resp.encoding = resp.encoding or "utf-8"
    return resp.text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Save one web page as a draft knowledge-base article.")
    ap.add_argument("url")
    ap.add_argument("--category", required=True)
    ap.add_argument("--source", required=True, help='e.g. "Internal Revenue Service (IRS)"')
    ap.add_argument("--title", help="override the detected title")
    ap.add_argument("--license-note", default="CHECK SITE POLICY AND REPLACE THIS TEXT")
    ap.add_argument("--out-dir", default="knowledge_base/articles")
    args = ap.parse_args(argv)

    if not args.url.startswith(("http://", "https://")):
        print("URL must start with http:// or https://")
        return 2
    try:
        html = fetch_html(args.url)
    except Exception as exc:  # network, 403, 404 ...
        print(f"Could not fetch the page ({type(exc).__name__}: {exc}).")
        print("Fallback: open the page in your browser, copy the article text, and paste it "
              "into a copy of knowledge_base/ARTICLE_TEMPLATE.md.")
        return 1

    title, body = extract_markdown(html)
    title = args.title or title or "Untitled"
    words = len(body.split())
    out = Path(args.out_dir) / args.category / f"{slugify(title)}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"{out} already exists - not overwriting. Delete it or pass --title.")
        return 1
    out.write_text(build_draft(title, body, category=args.category, source_name=args.source,
                               source_url=args.url, license_note=args.license_note),
                   encoding="utf-8")
    print(f"Saved draft: {out}  ({words} words)")
    if words < 100:
        print("WARNING: very little text found - the page may load content with JavaScript. "
              "Copy the text by hand instead.")
    print("Next: open it, remove leftovers, fix license_note, then run "
          "python -m src.rag.validate_articles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
