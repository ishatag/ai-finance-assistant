"""The two network fetchers, tested with fake libraries so nothing touches the internet."""

import sys
import types

import pytest

from src.data.errors import DataSourceUnavailable, InvalidTickerError
from src.data.providers import fetch_alpha_vantage, fetch_yfinance


class FakeFrame:
    def __init__(self, closes):
        self._closes = closes
        self.empty = not closes

    def __getitem__(self, key):
        return types.SimpleNamespace(tolist=lambda: self._closes)


def install_fake_yfinance(monkeypatch, closes=None, boom=False, currency="USD"):
    class Ticker:
        def __init__(self, symbol):
            self.fast_info = {"currency": currency}

        def history(self, period, timeout):
            if boom:
                raise RuntimeError("rate limited")
            return FakeFrame(closes)

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=Ticker))


def test_yfinance_success(monkeypatch):
    install_fake_yfinance(monkeypatch, [100.0, 102.0])
    q = fetch_yfinance("AAPL")
    assert q.price == 102.0 and q.previous_close == 100.0 and q.source == "yfinance"


def test_yfinance_unknown_ticker(monkeypatch):
    install_fake_yfinance(monkeypatch, [])
    with pytest.raises(InvalidTickerError):
        fetch_yfinance("ZZZZ")


def test_yfinance_failure_becomes_unavailable_without_raw_text(monkeypatch):
    install_fake_yfinance(monkeypatch, boom=True)
    with pytest.raises(DataSourceUnavailable) as err:
        fetch_yfinance("AAPL")
    assert "rate limited" not in str(err.value)


def test_alpha_vantage_success_and_key_never_in_errors(monkeypatch):
    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"Global Quote": {"05. price": "10.5", "08. previous close": "10"}}

    monkeypatch.setitem(sys.modules, "requests", types.SimpleNamespace(get=lambda *a, **k: Resp()))
    assert fetch_alpha_vantage("AAPL", "SECRETKEY").price == 10.5

    def boom(*a, **k):
        raise RuntimeError("https://x?apikey=SECRETKEY")

    monkeypatch.setitem(sys.modules, "requests", types.SimpleNamespace(get=boom))
    with pytest.raises(DataSourceUnavailable) as err:
        fetch_alpha_vantage("AAPL", "SECRETKEY")
    assert "SECRETKEY" not in str(err.value)
