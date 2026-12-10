import pytest

from src.data.errors import DataSourceUnavailable, InvalidTickerError
from src.data.market_data import MarketDataService, normalize_symbol, safe_get_quote
from src.data.models import Quote


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def make_quote(symbol="AAPL", source="fake", price=100.0):
    return Quote(symbol=symbol, price=price, previous_close=95.0, currency="USD", source=source)


class FakeProvider:
    """A pretend data source: replays a list of outcomes (a Quote, or an exception to raise)."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def __call__(self, symbol):
        self.calls += 1
        outcome = self.outcomes[min(self.calls - 1, len(self.outcomes) - 1)]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_service(*providers, ttl=300, retries=2, clock=None):
    sleeps = []
    service = MarketDataService(
        list(providers), cache_ttl=ttl, max_retries=retries, retry_base_delay=0.5,
        clock=clock, sleep=sleeps.append,
    )
    return service, sleeps


# ---------- symbol validation ----------

def test_normalize_symbol_cleans_and_uppercases():
    assert normalize_symbol("  aapl ") == "AAPL"
    assert normalize_symbol("brk-b") == "BRK-B"
    assert normalize_symbol("^gspc") == "^GSPC"


@pytest.mark.parametrize("bad", ["", "   ", "DROP TABLE", "A" * 11, "AA PL", "$$$", None, 123])
def test_normalize_symbol_rejects_junk(bad):
    with pytest.raises(InvalidTickerError):
        normalize_symbol(bad)


def test_bad_symbol_never_reaches_a_provider():
    provider = FakeProvider(make_quote())
    service, _ = make_service(("p", provider))
    with pytest.raises(InvalidTickerError):
        service.get_quote("not a ticker!")
    assert provider.calls == 0


# ---------- happy path and cache ----------

def test_returns_the_quote_from_the_provider():
    service, _ = make_service(("p", FakeProvider(make_quote(price=123.45))))
    assert service.get_quote("aapl").price == 123.45


def test_second_call_comes_from_cache():
    provider = FakeProvider(make_quote())
    service, _ = make_service(("p", provider))
    first = service.get_quote("AAPL")
    second = service.get_quote("AAPL")
    assert provider.calls == 1
    assert first.from_cache is False
    assert second.from_cache is True


def test_cache_expires_and_refetches():
    clock = FakeClock()
    provider = FakeProvider(make_quote())
    service, _ = make_service(("p", provider), ttl=300, clock=clock)
    service.get_quote("AAPL")
    clock.now = 301
    service.get_quote("AAPL")
    assert provider.calls == 2


# ---------- failures ----------

def test_invalid_ticker_is_not_retried_and_backup_is_not_asked():
    primary = FakeProvider(InvalidTickerError("nope"))
    backup = FakeProvider(make_quote())
    service, sleeps = make_service(("primary", primary), ("backup", backup))
    with pytest.raises(InvalidTickerError):
        service.get_quote("ZZZZ")
    assert primary.calls == 1
    assert backup.calls == 0
    assert sleeps == []


def test_temporary_failure_is_retried_then_succeeds():
    primary = FakeProvider(DataSourceUnavailable("x"), DataSourceUnavailable("x"), make_quote())
    service, sleeps = make_service(("primary", primary), retries=3)
    assert service.get_quote("AAPL").price == 100.0
    assert primary.calls == 3
    assert sleeps == [0.5, 1.0]


def test_falls_back_to_backup_when_primary_stays_down():
    primary = FakeProvider(DataSourceUnavailable("down"))
    backup = FakeProvider(make_quote(source="backup"))
    service, _ = make_service(("primary", primary), ("backup", backup), retries=2)
    quote = service.get_quote("AAPL")
    assert quote.source == "backup"
    assert primary.calls == 3  # first try + 2 retries
    assert backup.calls == 1


def test_all_sources_down_raises_clear_error():
    service, _ = make_service(
        ("primary", FakeProvider(DataSourceUnavailable("a"))),
        ("backup", FakeProvider(DataSourceUnavailable("b"))),
        retries=1,
    )
    with pytest.raises(DataSourceUnavailable, match="All market data sources failed"):
        service.get_quote("AAPL")


# ---------- the agent-facing wrapper ----------

def test_safe_get_quote_success_shape():
    service, _ = make_service(("p", FakeProvider(make_quote())))
    result = safe_get_quote("AAPL", service)
    assert result["ok"] is True
    assert result["quote"]["symbol"] == "AAPL"
    assert result["quote"]["change_pct"] == pytest.approx(5.26, abs=0.01)


def test_safe_get_quote_never_raises_for_bad_ticker():
    service, _ = make_service(("p", FakeProvider(InvalidTickerError("nope"))))
    result = safe_get_quote("ZZZZ", service)
    assert result == {"ok": False, "error_type": "invalid_ticker", "message": "nope"}


def test_safe_get_quote_hides_internal_details_when_sources_down():
    service, _ = make_service(("p", FakeProvider(DataSourceUnavailable("secret internal detail"))), retries=0)
    result = safe_get_quote("AAPL", service)
    assert result["ok"] is False
    assert result["error_type"] == "data_unavailable"
    assert "secret internal detail" not in result["message"]
