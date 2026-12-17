"""Company profiles: parsing messy provider data, caching, retries, and the never-raise wrapper."""

import sys
import types

import pytest

from src.data import company
from src.data.company import (CompanyService, fetch_company_yfinance, format_money_short, profile_facts,
                              profile_from_info, safe_get_company_profile)
from src.data.errors import DataSourceUnavailable, InvalidTickerError

INFO = {
    "longName": "Example Corp.", "quoteType": "EQUITY", "sector": "Technology", "industry": "Software",
    "website": "https://example.com", "fullTimeEmployees": 1500, "marketCap": 3.45e12, "trailingPE": 31.2,
    "forwardPE": 27.9, "totalRevenue": 4.1e11, "profitMargins": 0.2456, "fiftyTwoWeekLow": 150.5,
    "fiftyTwoWeekHigh": 260.25, "currency": "USD",
    "companyOfficers": [
        {"name": "Jane Doe", "title": "Chief Executive Officer", "totalPay": 1},
        {"name": "John Roe", "title": "Chief Financial Officer"},
        {"name": "", "title": "No name"},
        "not a dict",
    ],
}


def test_profile_from_info_reads_the_fields():
    p = profile_from_info("EXM", INFO)
    assert (p.name, p.sector, p.industry, p.employees) == ("Example Corp.", "Technology", "Software", 1500)
    assert p.profit_margin_pct == 24.6 and p.trailing_pe == 31.2 and p.size_group == "Mega-cap"
    assert p.executives == (("Jane Doe", "Chief Executive Officer"), ("John Roe", "Chief Financial Officer"))


def test_profile_from_info_cleans_bad_values():
    p = profile_from_info("EXM", {"shortName": "  Odd   Name ", "trailingPE": -5, "marketCap": "NaN", "totalRevenue": "x",
                                  "profitMargins": float("inf"), "fullTimeEmployees": 0, "companyOfficers": None})
    assert p.name == "Odd Name"
    assert p.trailing_pe is None and p.market_cap is None and p.revenue is None
    assert p.profit_margin_pct is None and p.employees is None and p.executives == ()


@pytest.mark.parametrize("info", [{}, None, "text", {"sector": "Tech"}, {"longName": "  "}])
def test_profile_without_a_name_is_an_invalid_ticker(info):
    with pytest.raises(InvalidTickerError):
        profile_from_info("ZZZZ", info)


def test_executive_list_is_capped_and_text_truncated():
    many = [{"name": f"Person {i}", "title": "T" * 200} for i in range(20)]
    p = profile_from_info("EXM", {"longName": "X", "companyOfficers": many})
    assert len(p.executives) == company.MAX_EXECUTIVES
    assert len(p.executives[0][1]) == company.MAX_TEXT


@pytest.mark.parametrize("cap, group", [(3e11, "Mega-cap"), (5e10, "Large-cap"), (5e9, "Mid-cap"), (5e8, "Small-cap"), (1e6, "Micro-cap")])
def test_size_groups(cap, group):
    assert profile_from_info("X", {"longName": "X", "marketCap": cap}).size_group == group


def test_size_group_unknown_without_market_cap():
    assert profile_from_info("X", {"longName": "X"}).size_group is None


@pytest.mark.parametrize("value, text", [(None, "n/a"), (3.45e12, "$3.45 trillion"), (5.123e9, "$5.12 billion"),
                                         (7.5e6, "$7.50 million"), (950, "$950")])
def test_format_money_short(value, text):
    assert format_money_short(value) == text


def test_facts_text_contains_formatted_numbers_leaders_and_caveat():
    facts = profile_facts(profile_from_info("EXM", INFO).to_dict())
    assert "$3.45 trillion (Mega-cap)" in facts and "$410.00 billion" in facts
    assert "Profit margin: 24.6%" in facts and "Trailing price-to-earnings ratio: 31.2" in facts
    assert "Jane Doe (Chief Executive Officer)" in facts
    assert "may be out of date" in facts


def test_facts_text_for_a_fund_or_loss_making_company():
    fund = profile_facts(profile_from_info("VTI", {"longName": "A Fund", "quoteType": "ETF"}).to_dict())
    assert "No company leaders are listed" in fund and "price-to-earnings" not in fund
    loss = profile_facts(profile_from_info("LOSS", {"longName": "Loss Co", "quoteType": "EQUITY", "trailingPE": -3}).to_dict())
    assert "not available (the company may not be profitable)" in loss


# --- service ---------------------------------------------------------------------------------

class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def make_service(fetch, clock=None, retries=2):
    return CompanyService(fetch, max_retries=retries, retry_base_delay=0.1, clock=clock or Clock(), sleep=lambda s: None)


def test_service_caches_and_expires():
    calls, clock = [], Clock()

    def fetch(symbol):
        calls.append(symbol)
        return profile_from_info(symbol, INFO)

    service = make_service(fetch, clock)
    service.get("exm"), service.get("EXM")
    assert calls == ["EXM"]
    clock.now = company.COMPANY_CACHE_TTL + 1
    service.get("EXM")
    assert calls == ["EXM", "EXM"]


def test_service_retries_then_succeeds():
    attempts = []

    def fetch(symbol):
        attempts.append(1)
        if len(attempts) < 3:
            raise DataSourceUnavailable("flaky")
        return profile_from_info(symbol, INFO)

    assert make_service(fetch).get("EXM").name == "Example Corp." and len(attempts) == 3


def test_service_gives_up_after_the_retries():
    def fetch(symbol):
        raise DataSourceUnavailable("down")

    with pytest.raises(DataSourceUnavailable):
        make_service(fetch).get("EXM")


def test_invalid_ticker_is_not_retried():
    attempts = []

    def fetch(symbol):
        attempts.append(1)
        raise InvalidTickerError("no such company")

    with pytest.raises(InvalidTickerError):
        make_service(fetch).get("EXM")
    assert len(attempts) == 1


def test_bad_symbol_format_is_rejected_before_any_fetch():
    called = []
    with pytest.raises(InvalidTickerError):
        make_service(lambda s: called.append(s)).get("not a ticker!!")
    assert called == []


# --- safe wrapper ----------------------------------------------------------------------------

def test_safe_wrapper_success_and_failures():
    ok = safe_get_company_profile("EXM", make_service(lambda s: profile_from_info(s, INFO)))
    assert ok["ok"] and ok["profile"]["name"] == "Example Corp."

    def invalid(symbol):
        raise InvalidTickerError("nothing found")

    assert safe_get_company_profile("EXM", make_service(invalid))["error_type"] == "invalid_ticker"

    def down(symbol):
        raise DataSourceUnavailable("secret-url?key=sk-abc")

    out = safe_get_company_profile("EXM", make_service(down, retries=0))
    assert out["error_type"] == "data_unavailable" and "sk-" not in str(out)

    def weird(symbol):
        raise RuntimeError("boom sk-abcdefghijklmnop")

    out = safe_get_company_profile("EXM", make_service(weird))
    assert out["ok"] is False and "sk-" not in str(out)


def test_default_service_is_built_from_config(monkeypatch):
    company.get_default_company_service.cache_clear()
    service = company.get_default_company_service()
    assert isinstance(service, CompanyService)
    company.get_default_company_service.cache_clear()


# --- the yfinance fetcher, with a fake library -----------------------------------------------

def install_fake_yfinance(monkeypatch, info=None, boom=False):
    class Ticker:
        def __init__(self, symbol):
            pass

        @property
        def info(self):
            if boom:
                raise RuntimeError("429 sk-SECRET")
            return info

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=Ticker))


def test_fetch_company_yfinance(monkeypatch):
    install_fake_yfinance(monkeypatch, INFO)
    assert fetch_company_yfinance("EXM").name == "Example Corp."


def test_fetch_company_yfinance_failure_hides_details(monkeypatch):
    install_fake_yfinance(monkeypatch, boom=True)
    with pytest.raises(DataSourceUnavailable) as exc:
        fetch_company_yfinance("EXM")
    assert "SECRET" not in str(exc.value) and "RuntimeError" in str(exc.value)


def test_fetch_company_yfinance_unknown_symbol(monkeypatch):
    install_fake_yfinance(monkeypatch, {})
    with pytest.raises(InvalidTickerError):
        fetch_company_yfinance("ZZZZ")
