import pytest

from src.data.errors import DataSourceUnavailable, InvalidTickerError
from src.data.providers import parse_alpha_vantage, quote_from_closes


def test_quote_from_closes_uses_last_two_closes():
    q = quote_from_closes("AAPL", [100.0, 110.0], "USD", "yfinance")
    assert q.price == 110.0
    assert q.previous_close == 100.0
    assert q.change == pytest.approx(10.0)
    assert q.change_pct == pytest.approx(10.0)


def test_quote_from_closes_with_single_day_has_no_change():
    q = quote_from_closes("AAPL", [100.0], "USD", "yfinance")
    assert q.previous_close is None
    assert q.change is None and q.change_pct is None


def test_quote_from_closes_ignores_nan():
    q = quote_from_closes("AAPL", [100.0, float("nan")], "USD", "yfinance")
    assert q.price == 100.0


def test_empty_history_means_invalid_ticker():
    with pytest.raises(InvalidTickerError):
        quote_from_closes("ZZZZZ", [], "USD", "yfinance")


def test_alpha_vantage_parses_a_normal_response():
    payload = {"Global Quote": {"05. price": "190.50", "08. previous close": "188.00"}}
    q = parse_alpha_vantage("AAPL", payload)
    assert q.price == 190.5
    assert q.previous_close == 188.0
    assert q.source == "alpha_vantage"


def test_alpha_vantage_rate_limit_is_unavailable_not_invalid():
    with pytest.raises(DataSourceUnavailable):
        parse_alpha_vantage("AAPL", {"Note": "Thank you for using Alpha Vantage! call frequency is 25 per day"})


def test_alpha_vantage_empty_quote_is_invalid_ticker():
    with pytest.raises(InvalidTickerError):
        parse_alpha_vantage("ZZZZZ", {"Global Quote": {}})
