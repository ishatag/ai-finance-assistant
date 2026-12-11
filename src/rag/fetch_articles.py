"""Fetch official web pages and save them as DRAFT articles in the knowledge-base format.

This speeds up collection; it does not replace review. Every draft lands in knowledge_base/drafts/,
which the index never reads. You check each one, then move it into knowledge_base/articles/.

    # one page
    python -m src.rag.fetch_articles --url https://www.irs.gov/taxtopics/tc409 --category taxes --slug capital-gains

    # many pages from a CSV (columns: url,category,slug   - slug and title are optional)
    python -m src.rag.fetch_articles --csv knowledge_base/sources.csv

Rules the script enforces (see knowledge_base/README.md "Reuse rules"):
  * Only .gov / .mil sites unless you pass --allow-non-gov (and then only if you have checked the licence).
  * robots.txt is respected. If a site disallows automated access (TreasuryDirect does, for example),
    the page is skipped and you copy it by hand using ARTICLE_TEMPLATE.md.
  * Waits between requests so we are polite to the sites.

Extraction uses `trafilatura` if installed (best: removes menus/footers, keeps headings),
otherwise falls back to BeautifulSoup. Install with:  pip install trafilatura beautifulsoup4
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
import sys
import time
import urllib.robotparser
from pathlib import Path
from urllib.parse import urlparse

import requests

from src.core.config import PROJECT_ROOT, load_config

USER_AGENT = "AI-Finance-Assistant-Student-Project/1.0 (educational knowledge base; contact via README)"
DELAY_SECONDS = 2.0
TIMEOUT = 30

# Friendly source names for the citation. Unknown hosts fall back to the host name.
SOURCE_NAMES = {
    "www.investor.gov": "Investor.gov (U.S. Securities and Exchange Commission)",
    "www.sec.gov": "U.S. Securities and Exchange Commission (SEC)",
    "www.irs.gov": "Internal Revenue Service (IRS)",
    "www.consumerfinance.gov": "Consumer Financial Protection Bureau (CFPB)",
    "www.dol.gov": "U.S. Department of Labor (EBSA)",
    "www.ssa.gov": "Social Security Administration (SSA)",
    "www.treasurydirect.gov": "TreasuryDirect (U.S. Department of the Treasury)",
    "www.federalreserve.gov": "Board of Governors of the Federal Reserve System",
    "www.bls.gov": "U.S. Bureau of Labor Statistics (BLS)",
    "www.fdic.gov": "Federal Deposit Insurance Corporation (FDIC)",
    "www.mymoney.gov": "MyMoney.gov",
    "studentaid.gov": "Federal Student Aid (U.S. Department of Education)",
}

GOV_LICENSE_NOTE = "U.S. federal government work (17 U.S.C. 105); text only, source credited"

_robots_cache: dict[str, urllib.robotparser.RobotFileParser | None] = {}


class FetchError(RuntimeError):
    pass


# --------------------------------------------------------------------------- helpers

def slugify(text: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return text[:60].rstrip("-") or "article"


def is_gov_host(host: str) -> bool:
    return host.endswith(".gov") or host.endswith(".mil")


def robots_allows(url: str) -> bool:
    parsed = urlparse(url)
    base = f"{parsed.scheme}://{parsed.netloc}"
    if base not in _robots_cache:
        rp = urllib.robotparser.RobotFileParser()
        try:
            resp = requests.get(base + "/robots.txt", headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
            if resp.status_code >= 400:
                rp = None  # no robots.txt -> allowed
            else:
                rp.parse(resp.text.splitlines())
        except requests.RequestException:
            rp = None
        _robots_cache[base] = rp
    rp = _robots_cache[base]
    return True if rp is None else rp.can_fetch(USER_AGENT, url)


def download(url: str) -> str:
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
    if resp.status_code != 200:
        raise FetchError(f"HTTP {resp.status_code}")
    ctype = resp.headers.get("Content-Type", "")
    if "html" not in ctype:
        raise FetchError(f"not an HTML page ({ctype or 'unknown type'}); PDFs must be copied by hand")
    resp.encoding = resp.encoding or resp.apparent_encoding
    return resp.text


def extract(html: str, url: str) -> tuple[str, str]:
    """Return (title, markdown_body)."""
    try:
        import trafilatura  # type: ignore
    except ImportError:
        trafilatura = None

    if trafilatura is not None:
        body = trafilatura.extract(
            html, url=url, output_format="markdown", include_links=False,
            include_images=False, include_tables=True, include_comments=False, favor_precision=True,
        ) or ""
        meta = trafilatura.extract_metadata(html, default_url=url)
        title = (meta.title if meta and meta.title else "") or ""
        return clean_title(title), normalise_markdown(body)

    try:
        from bs4 import BeautifulSoup  # type: ignore
    except ImportError as exc:
        raise FetchError("install trafilatura (recommended) or beautifulsoup4: "
                         "pip install trafilatura beautifulsoup4") from exc

    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript", "svg"]):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    lines: list[str] = []
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        text = " ".join(el.get_text(" ", strip=True).split())
        if not text:
            continue
        if el.name in {"h1", "h2"}:
            lines.append(f"\n## {text}\n")
        elif el.name in {"h3", "h4"}:
            lines.append(f"\n### {text}\n")
        elif el.name == "li":
            lines.append(f"- {text}")
        else:
            lines.append(f"\n{text}\n")
    return clean_title(title), normalise_markdown("\n".join(lines))


def clean_title(title: str) -> str:
    # "Topic no. 409, Capital gains and losses | Internal Revenue Service" -> before the "|"
    return re.split(r"\s+[|–—-]\s+", title.strip())[0].strip()


def normalise_markdown(body: str) -> str:
    # The template uses "## " headings; demote a top-level "# " heading so the title is not repeated.
    body = re.sub(r"^# (?=\S)", "## ", body, flags=re.MULTILINE)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


def yaml_value(text: str) -> str:
    """Quote a front-matter value if it could break YAML (colons, quotes, leading symbols)."""
    if re.search(r"[:#'\"\[\]{}]|^[-?!&*@`%|>]", text):
        return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return text


def build_markdown(*, title: str, category: str, source_name: str, url: str,
                   license_note: str, body: str) -> str:
    today = dt.date.today().isoformat()
    return (
        "---\n"
        f"title: {yaml_value(title)}\n"
        f"category: {category}\n"
        f"source_name: {yaml_value(source_name)}\n"
        f"source_url: {url}\n"
        f"license_note: {yaml_value(license_note)}\n"
        f"retrieved: {today}\n"
        "---\n"
        f"{body}\n"
    )


# --------------------------------------------------------------------------- main work

def fetch_one(row: dict, *, categories: list[str], drafts_dir: Path, allow_non_gov: bool,
              overwrite: bool) -> str:
    url = (row.get("url") or "").strip()
    category = (row.get("category") or "").strip()
    if not re.match(r"^https?://\S+$", url):
        raise FetchError("missing or invalid url")
    if category not in categories:
        raise FetchError(f"unknown category '{category}'. Allowed: {', '.join(categories)}")

    host = urlparse(url).netloc.lower()
    if not is_gov_host(host) and not allow_non_gov:
        raise FetchError(f"{host} is not a .gov site; skipped (see Reuse rules, or pass --allow-non-gov)")
    if not robots_allows(url):
        raise FetchError(f"{host} robots.txt disallows automated access; copy this page by hand")

    html = download(url)
    page_title, body = extract(html, url)
    title = (row.get("title") or "").strip() or page_title or "Untitled"
    slug = (row.get("slug") or "").strip() or slugify(title)

    out = drafts_dir / category / f"{slug}.md"
    if out.exists() and not overwrite:
        raise FetchError(f"{out.as_posix()} already exists (use --overwrite)")

    words = len(body.split())
    if words < 100:
        raise FetchError(f"only {words} words extracted; the page is probably script-rendered. Copy by hand")

    license_note = GOV_LICENSE_NOTE if is_gov_host(host) else "CHECK LICENCE BEFORE USE"
    text = build_markdown(title=title, category=category, source_name=SOURCE_NAMES.get(host, host),
                          url=url, license_note=license_note, body=body)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")

    note = ""
    if words < 300:
        note = "  (short: under 300 words)"
    elif words > 1500:
        note = "  (long: over 1,500 words; consider trimming or splitting)"
    return f"{out.as_posix()}  [{words} words]{note}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch official pages as draft knowledge-base articles.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", help="a single page to fetch")
    src.add_argument("--csv", help="CSV file with columns url,category[,slug][,title]")
    parser.add_argument("--category", help="category for --url")
    parser.add_argument("--slug", help="file name (without .md) for --url")
    parser.add_argument("--title", help="override the page title for --url")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "knowledge_base" / "drafts"),
                        help="drafts folder (default: knowledge_base/drafts)")
    parser.add_argument("--allow-non-gov", action="store_true", help="allow non-.gov sites (check licence!)")
    parser.add_argument("--overwrite", action="store_true", help="replace drafts that already exist")
    args = parser.parse_args(argv)

    categories = load_config()["rag"]["categories"]
    drafts_dir = Path(args.out)

    if args.url:
        if not args.category:
            parser.error("--category is required with --url")
        rows = [{"url": args.url, "category": args.category, "slug": args.slug or "", "title": args.title or ""}]
    else:
        with open(args.csv, newline="", encoding="utf-8-sig") as fh:
            rows = [r for r in csv.DictReader(fh) if (r.get("url") or "").strip()
                    and not (r.get("url") or "").lstrip().startswith("#")]

    ok, failed = 0, []
    for i, row in enumerate(rows, 1):
        url = (row.get("url") or "").strip()
        try:
            print(f"[{i}/{len(rows)}] OK   {fetch_one(row, categories=categories, drafts_dir=drafts_dir, allow_non_gov=args.allow_non_gov, overwrite=args.overwrite)}")
            ok += 1
        except (FetchError, requests.RequestException) as exc:
            failed.append((url, str(exc)))
            print(f"[{i}/{len(rows)}] SKIP {url}\n         {exc}")
        if i < len(rows):
            time.sleep(DELAY_SECONDS)

    print(f"\nSaved {ok} draft(s) to {drafts_dir.as_posix()}/  -  skipped {len(failed)}.")
    if ok:
        print("Next: open each draft, delete leftover menus/'related links', check the numbers have a tax\n"
              "year where they change yearly, then MOVE it to knowledge_base/articles/<category>/ and run:\n"
              "    python -m src.rag.validate_articles")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
