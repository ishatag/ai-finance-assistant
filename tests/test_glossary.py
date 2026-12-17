"""The glossary data and search (pure, no Streamlit)."""

from src.web_app.glossary_data import GROUPS, TERMS, filter_terms


def test_every_term_is_complete_and_in_a_known_group():
    names = [t[0] for t in TERMS]
    assert len(names) == len(set(names)), "duplicate term"
    for term, meaning, group, question in TERMS:
        assert term and meaning and question.endswith("?")
        assert group in GROUPS
        assert len(meaning.split()) <= 40, f"{term}: keep definitions short"


def test_no_advice_wording_in_definitions():
    banned = ("you should", "guaranteed", "best investment", "will go up")
    for term, meaning, *_ in TERMS:
        assert not any(b in meaning.lower() for b in banned), term


def test_search_matches_term_or_meaning_case_insensitively():
    assert [t[0] for t in filter_terms("fomo")] == ["FOMO"]
    assert "ETF" in [t[0] for t in filter_terms("many investments")]


def test_group_filter_and_sorting():
    slang = filter_terms(group="Slang")
    assert slang and all(t[2] == "Slang" for t in slang)
    names = [t[0].lower() for t in slang]
    assert names == sorted(names)
    assert len(filter_terms(group="All")) == len(TERMS)


def test_no_match_returns_empty_list():
    assert filter_terms("zzzzqqq") == []
