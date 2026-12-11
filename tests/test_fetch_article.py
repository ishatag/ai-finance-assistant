from src.rag.fetch_article import build_draft, extract_markdown, slugify

HTML = """
<html><head><title>Site | Capital Gains</title><script>var x=1;</script></head>
<body>
<nav><ul><li>Home</li><li>Menu</li></ul></nav>
<main>
  <h1>Capital Gains and Losses</h1>
  <p>When you sell an asset for more than you paid, the profit is a <b>capital gain</b>.</p>
  <h2>Short term</h2>
  <p>Held one year or less.</p>
  <ul><li>Taxed as ordinary income</li></ul>
</main>
<footer><p>Copyright junk</p></footer>
</body></html>
"""


def test_extracts_main_content_only():
    title, body = extract_markdown(HTML)
    assert title == "Capital Gains and Losses"
    assert "## Short term" in body
    assert "- Taxed as ordinary income" in body
    assert "capital gain." in body
    for junk in ("Menu", "Copyright junk", "var x"):
        assert junk not in body


def test_falls_back_to_body_without_main():
    title, body = extract_markdown("<body><h1>T</h1><p>Hello world</p></body>")
    assert title == "T" and "Hello world" in body


def test_slug_and_front_matter():
    assert slugify("Capital Gains & Losses (2026)!") == "capital-gains-losses-2026"
    draft = build_draft("T", "body", category="taxes", source_name="IRS",
                        source_url="https://x.gov/a", license_note="n")
    assert draft.startswith("---\ntitle: T\ncategory: taxes\n")
    assert "source_url: https://x.gov/a" in draft
