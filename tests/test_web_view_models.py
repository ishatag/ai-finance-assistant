import json

import pytest

from src.core.portfolio import Holding, PortfolioError
from src.web_app.view_models import (answer_to_view, build_dashboard, build_market_rows, change_series,
                                     error_view, escape_dollars, history_for_assistant, holdings_from_rows,
                                     holdings_from_upload, holdings_to_rows, market_table, parse_watchlist,
                                     plain_text, setup_status)
from src.workflow.synthesizer import FinalAnswer, synthesize


def out(agent, text="t", sources=None, grounded=True, status="ok"):
    return {"agent": agent, "label": agent.upper(), "text": text, "sources": sources or [], "grounded": grounded, "status": status}


def src(title, url="https://x.gov/a"):
    return {"title": title, "source_name": "S", "source_url": url, "category": "c"}


def final(*results, order=None):
    order = order or [r["agent"] for r in results]
    return FinalAnswer.from_dict(synthesize(list(results), order))


# ---- text and chat

def test_escape_dollars():
    assert escape_dollars("$5,000 to $50,000") == r"\$5,000 to \$50,000"


def test_single_answer_view_has_no_section_label_and_hides_na_urls():
    view = answer_to_view(final(out("finance_qa", "Costs $5.", [src("A"), src("B", "n/a")])))
    s = view["sections"][0]
    assert s["label"] == "" and s["text"] == r"Costs \$5."
    assert [x["url"] for x in s["sources"]] == ["https://x.gov/a", None]
    assert view["routed_to"] == ["FINANCE_QA"] and view["disclaimer"]


def test_multi_answer_view_labels_each_section():
    view = answer_to_view(final(out("finance_qa"), out("tax_education")))
    assert [s["label"] for s in view["sections"]] == ["FINANCE_QA", "TAX_EDUCATION"]


def test_error_view_and_plain_text_round_trip():
    view = error_view("Cost is $5")
    assert view["sections"][0]["status"] == "error" and view["disclaimer"] == ""
    assert plain_text(view) == "Cost is $5"


def test_history_for_assistant_limits_and_maps_roles():
    messages = [{"role": "user", "content": f"q{i}"} if i % 2 == 0 else {"role": "assistant", "plain": f"a{i}"} for i in range(20)]
    history = history_for_assistant(messages, max_messages=4)
    assert len(history) == 4 and history[-1] == {"role": "assistant", "content": "a19"}


# ---- holdings input

def test_rows_blank_lines_are_ignored_and_nan_cost_is_none():
    nan = float("nan")
    rows = [{"symbol": "aapl", "shares": 2, "cost_basis_per_share": nan},
            {"symbol": None, "shares": nan, "cost_basis_per_share": None},
            {"symbol": "", "shares": "", "cost_basis_per_share": ""}]
    holdings = holdings_from_rows(rows)
    assert holdings == [Holding("AAPL", 2.0, None)]


def test_rows_all_blank_or_partial_give_friendly_errors():
    with pytest.raises(PortfolioError, match="at least one"):
        holdings_from_rows([{"symbol": None, "shares": None, "cost_basis_per_share": None}])
    with pytest.raises(PortfolioError):
        holdings_from_rows([{"symbol": "AAPL", "shares": None, "cost_basis_per_share": None}])


def test_upload_csv_and_json():
    csv_bytes = b"symbol,shares,cost_basis_per_share\nVTI,3,200\n"
    assert holdings_from_upload("p.csv", csv_bytes)[0] == Holding("VTI", 3.0, 200.0)
    json_bytes = json.dumps([{"symbol": "BND", "shares": 4}]).encode()
    assert holdings_from_upload("p.json", json_bytes)[0].symbol == "BND"


@pytest.mark.parametrize("name,data", [("p.json", b"{oops"), ("p.json", b"[]"), ("p.json", b'["x"]'), ("p.csv", b"\xff\xfe\x00bad")])
def test_bad_uploads_raise_portfolio_error(name, data):
    with pytest.raises(PortfolioError):
        holdings_from_upload(name, data)


def test_holdings_to_rows_round_trip():
    holdings = [Holding("AAPL", 2.0, 100.0), Holding("BND", 1.0)]
    assert holdings_from_rows(holdings_to_rows(holdings)) == holdings


# ---- dashboard

def quote(symbol, price):
    return {"ok": True, "quote": {"symbol": symbol, "price": price, "source": "yfinance"}}


def fake_quotes(table):
    return lambda s: table.get(s, {"ok": False, "message": "no data"})


def test_dashboard_metrics_table_and_charts():
    holdings = [Holding("AAPL", 10, 150.0), Holding("VTI", 20)]
    dash = build_dashboard(holdings, fake_quotes({"AAPL": quote("AAPL", 200.0), "VTI": quote("VTI", 100.0)}))
    labels = {m["label"]: m for m in dash.metrics}
    assert labels["Total value"]["value"] == "$4,000.00"
    assert labels["Gain / loss vs cost"]["value"] == "$500.00" and labels["Gain / loss vs cost"]["delta"] == "+33.3%"
    assert dash.allocation == [("AAPL", 50.0), ("VTI", 50.0)]
    assert dash.gain_loss == [("AAPL", 500.0)]  # VTI has no cost basis
    assert dash.table[0]["Symbol"] == "AAPL" and dash.table[1]["Gain/loss $"] is None


def test_dashboard_negative_money_and_unpriced():
    dash = build_dashboard([Holding("AAPL", 1, 300.0), Holding("ZZZZ", 1)], fake_quotes({"AAPL": quote("AAPL", 100.0)}))
    assert {m["label"]: m["value"] for m in dash.metrics}["Gain / loss vs cost"] == "-$200.00"
    assert dash.unpriced == ["ZZZZ"]


def test_dashboard_with_nothing_priced_raises_friendly_error():
    with pytest.raises(PortfolioError):
        build_dashboard([Holding("ZZZZ", 1)], fake_quotes({}))


def test_dashboard_flags_are_escaped_for_display():
    dash = build_dashboard([Holding("A", 1)], fake_quotes({"A": quote("A", 10.0)}))
    assert dash.flags and "$" not in "".join(dash.flags).replace("\\$", "")


# ---- market

def test_parse_watchlist():
    assert parse_watchlist("aapl, MSFT  nvda;aapl") == ["AAPL", "MSFT", "NVDA"]
    assert parse_watchlist("") == [] and len(parse_watchlist(",".join(f"T{i}" for i in range(20)))) == 8


def test_market_rows_and_table_and_series():
    def q(symbol):
        if symbol == "BAD":
            return {"ok": False, "message": "not valid"}
        return {"ok": True, "quote": {"symbol": symbol, "price": 10.0, "change": 1.0, "change_pct": 11.1, "currency": "USD",
                                      "source": "yfinance", "as_of": "t"}}

    rows = build_market_rows([("Apple", "AAPL"), ("Bad", "BAD")], q)
    assert rows[0]["ok"] and not rows[1]["ok"] and rows[1]["message"] == "not valid"
    table = market_table(rows)
    assert table[0]["Status"] == "OK" and table[1]["Status"] == "not valid" and table[1]["Price"] is None
    assert change_series(rows) == [("AAPL", 11.1)]


# ---- sidebar

def test_setup_status_never_exposes_keys():
    status = setup_status({"OPENAI_API_KEY": "sk-real", "TAVILY_API_KEY": "your-key-here"})
    by_label = {s["label"]: s["ok"] for s in status}
    assert by_label["OpenAI key (needed for chat)"] is True
    assert by_label["Tavily key (news)"] is False
    assert by_label["Alpha Vantage key (backup prices)"] is False
    assert "sk-real" not in str(status)


def test_fetch_quotes_keeps_order_and_handles_empty():
    from src.web_app.view_models import fetch_quotes

    assert fetch_quotes([], lambda s: {}) == []
    symbols = [f"S{i}" for i in range(9)]
    assert fetch_quotes(symbols, lambda s: {"sym": s}) == [{"sym": s} for s in symbols]


def test_pandas_missing_marker_is_treated_as_blank():
    class NAType:  # stands in for pandas.NA, whose truth value raises an error
        def __bool__(self):
            raise TypeError("boolean value of NA is ambiguous")

    rows = [{"symbol": "AAPL", "shares": 1, "cost_basis_per_share": NAType()},
            {"symbol": NAType(), "shares": NAType(), "cost_basis_per_share": NAType()}]
    assert holdings_from_rows(rows) == [Holding("AAPL", 1.0, None)]


# ---------------- company profile view ----------------

def _profile_result(**overrides):
    profile = {"symbol": "EXM", "name": "Example Corp.", "quote_type": "EQUITY", "sector": "Technology",
               "industry": "Software", "website": "https://example.com", "employees": 1500, "market_cap": 3.45e12,
               "market_cap_text": "$3.45 trillion", "size_group": "Mega-cap", "trailing_pe": 31.2, "forward_pe": None,
               "revenue": 4.1e11, "revenue_text": "$410.00 billion", "profit_margin_pct": 24.6, "week52_low": 150.5,
               "week52_high": 260.25, "currency": "USD", "source": "yfinance", "as_of": "2026-12-16T10:00:00+00:00",
               "executives": [{"name": "Jane Doe", "title": "Chief Executive Officer"}]}
    profile.update(overrides)
    return {"ok": True, "profile": profile}


def test_profile_view_formats_metrics_and_leaders():
    from src.web_app.view_models import profile_view

    view = profile_view(_profile_result())
    metrics = dict(view["metrics"])
    assert view["title"] == "Example Corp. (EXM)" and view["subtitle"] == "Technology | Software"
    assert metrics["Market cap"] == "$3.45 trillion" and metrics["Profit margin"] == "24.6%"
    assert metrics["P/E (trailing)"] == "31.2" and metrics["P/E (forward)"] == "n/a"
    assert metrics["52-week range"] == "150.50 to 260.25" and metrics["Employees"] == "1,500"
    assert view["executives"] == [{"Name": "Jane Doe", "Title": "Chief Executive Officer"}]
    assert view["website"] == "https://example.com" and "2026-12-16" in view["caption"] and "out of date" in view["caption"]


def test_profile_view_handles_a_fund_with_little_data_and_unsafe_websites():
    from src.web_app.view_models import profile_view

    sparse = _profile_result(sector=None, industry=None, quote_type="ETF", market_cap=None, size_group=None, revenue=None,
                             profit_margin_pct=None, trailing_pe=None, week52_low=None, week52_high=None, employees=None,
                             executives=[], website="javascript:alert(1)")
    view = profile_view(sparse)
    assert view["subtitle"] == "ETF" and view["executives"] == [] and view["website"] is None
    assert all(value == "n/a" for label, value in view["metrics"])


def test_profile_view_passes_errors_through():
    from src.web_app.view_models import profile_view

    assert profile_view({"ok": False, "message": "company down"}) == {"ok": False, "message": "company down"}
    assert profile_view({"ok": False})["message"]
