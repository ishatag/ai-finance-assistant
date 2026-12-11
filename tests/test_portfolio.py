import json

import pytest

from src.core.portfolio import (Holding, PortfolioError, PortfolioStore, analyze_portfolio,
                                load_portfolio, parse_holdings)


def test_parse_normalizes_and_merges_duplicates():
    rows = [{"symbol": "aapl", "shares": 10, "cost_basis_per_share": 100},
            {"symbol": "AAPL", "shares": 10, "cost_basis_per_share": 200},
            {"symbol": "msft", "shares": 5}]
    holdings = {h.symbol: h for h in parse_holdings(rows)}
    assert holdings["AAPL"].shares == 20 and holdings["AAPL"].cost_basis_per_share == 150
    assert holdings["MSFT"].cost_basis_per_share is None


def test_merge_with_a_missing_cost_basis_drops_the_cost():
    rows = [{"symbol": "AAPL", "shares": 1, "cost_basis_per_share": 100}, {"symbol": "AAPL", "shares": 1}]
    assert parse_holdings(rows)[0].cost_basis_per_share is None


@pytest.mark.parametrize("row", [
    {"symbol": "$$$", "shares": 1}, {"symbol": "AAPL", "shares": 0}, {"symbol": "AAPL", "shares": "abc"},
    {"symbol": "AAPL", "shares": -2}, {"symbol": "AAPL", "shares": 1, "cost_basis_per_share": -5},
    {"symbol": "AAPL", "shares": 1, "cost_basis_per_share": "x"}, {"shares": 1},
])
def test_bad_rows_raise_portfolio_error(row):
    with pytest.raises(PortfolioError):
        parse_holdings([row])


def test_load_json_and_csv(tmp_path):
    (tmp_path / "p.json").write_text(json.dumps([{"symbol": "VTI", "shares": 3}]))
    (tmp_path / "p.csv").write_text("symbol,shares,cost_basis_per_share\nVTI,3,200\n")
    assert load_portfolio(tmp_path / "p.json")[0].symbol == "VTI"
    assert load_portfolio(tmp_path / "p.csv")[0].cost_basis_per_share == 200


def test_load_problems_are_friendly(tmp_path):
    with pytest.raises(PortfolioError, match="not found"):
        load_portfolio(tmp_path / "missing.json")
    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(PortfolioError):
        load_portfolio(tmp_path / "bad.json")
    (tmp_path / "empty.json").write_text("[]")
    with pytest.raises(PortfolioError, match="non-empty"):
        load_portfolio(tmp_path / "empty.json")


def test_weights_sum_to_100_and_are_sorted():
    holdings = [Holding("A", 10), Holding("B", 10), Holding("C", 10)]
    result = analyze_portfolio(holdings, {"A": 10.0, "B": 30.0, "C": 60.0})
    assert [p.symbol for p in result.positions] == ["C", "B", "A"]
    assert sum(p.weight_pct for p in result.positions) == pytest.approx(100)
    assert result.total_value == pytest.approx(1000)
    assert result.top_weight_pct == pytest.approx(60)


def test_gain_loss_uses_cost_basis():
    result = analyze_portfolio([Holding("A", 10, 8.0), Holding("B", 5)], {"A": 10.0, "B": 20.0})
    a = next(p for p in result.positions if p.symbol == "A")
    assert a.gain_loss == pytest.approx(20) and a.gain_loss_pct == pytest.approx(25)
    assert result.total_gain_loss == pytest.approx(20)  # B has no cost basis, so it is excluded


def test_effective_holdings_for_equal_weights():
    holdings = [Holding(s, 1) for s in "ABCD"]
    result = analyze_portfolio(holdings, {s: 100.0 for s in "ABCD"})
    assert result.effective_holdings == pytest.approx(4)


def test_flags_for_concentrated_few_holdings():
    result = analyze_portfolio([Holding("A", 1), Holding("B", 1)], {"A": 90.0, "B": 10.0})
    text = " ".join(result.flags)
    assert "above the 25%" in text and "Only 2 holding" in text


def test_no_flags_for_a_balanced_portfolio():
    holdings = [Holding(s, 1) for s in "ABCDEF"]
    assert analyze_portfolio(holdings, {s: 100.0 for s in "ABCDEF"}).flags == []


def test_unpriced_holdings_are_reported_not_hidden():
    result = analyze_portfolio([Holding("A", 1), Holding("B", 1)], {"A": 10.0})
    assert result.unpriced == ["B"] and "Could not get a price for: B" in result.to_facts_text()


def test_nothing_priced_raises():
    with pytest.raises(PortfolioError):
        analyze_portfolio([Holding("A", 1)], {})


def test_store_returns_copies():
    store = PortfolioStore([Holding("A", 1)])
    store.get().append(Holding("B", 1))
    assert len(store.get()) == 1
    store.set([])
    assert store.get() == []
