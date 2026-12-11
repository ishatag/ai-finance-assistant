import math

import pytest

from src.data.errors import DataSourceUnavailable, InvalidTickerError
from src.data.history import HistoryService, history_from_series, safe_get_history


def test_series_drops_missing_values_and_rounds():
    points = history_from_series("X", ["a", "b", "c"], [1.234, float("nan"), None])
    assert points == [{"date": "a", "close": 1.23}]


def test_series_with_no_data_is_an_invalid_ticker():
    with pytest.raises(InvalidTickerError):
        history_from_series("X", ["a"], [math.nan])


class Counter:
    def __init__(self, *results):
        self.results, self.calls = list(results), []

    def __call__(self, symbol, period):
        self.calls.append((symbol, period))
        item = self.results.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def service(fetch, **kw):
    return HistoryService(fetch, sleep=lambda s: None, **kw)


POINTS = [{"date": "2026-12-01", "close": 10.0}]


def test_service_normalizes_validates_and_caches():
    fetch = Counter(POINTS)
    s = service(fetch)
    assert s.get(" aapl ", "1mo") == POINTS
    assert s.get("AAPL", "1mo") == POINTS
    assert fetch.calls == [("AAPL", "1mo")]


def test_service_rejects_bad_period_and_symbol_before_fetching():
    fetch = Counter()
    s = service(fetch)
    with pytest.raises(InvalidTickerError):
        s.get("AAPL", "10y")
    with pytest.raises(InvalidTickerError):
        s.get("$$$", "1mo")
    assert fetch.calls == []


def test_service_retries_transient_failures():
    fetch = Counter(DataSourceUnavailable("x"), POINTS)
    assert service(fetch, max_retries=2).get("AAPL") == POINTS and len(fetch.calls) == 2


def test_safe_get_history_never_raises():
    ok = safe_get_history("AAPL", "1mo", service(Counter(POINTS)))
    assert ok == {"ok": True, "points": POINTS}
    bad = safe_get_history("AAPL", "1mo", service(Counter(InvalidTickerError("nope"))))
    assert bad["ok"] is False and bad["error_type"] == "invalid_ticker"
    down = safe_get_history("AAPL", "1mo", service(Counter(*[DataSourceUnavailable("secret")] * 3), max_retries=2))
    assert down["ok"] is False and "secret" not in down["message"]
