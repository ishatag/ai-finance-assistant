import pytest

from src.utils.cache import TTLCache
from src.utils.retry import call_with_retry


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_cache_returns_value_before_expiry():
    clock = FakeClock()
    cache = TTLCache(60, clock=clock)
    cache.set("AAPL", 123)
    clock.now = 59
    assert cache.get("AAPL") == 123


def test_cache_forgets_value_after_expiry():
    clock = FakeClock()
    cache = TTLCache(60, clock=clock)
    cache.set("AAPL", 123)
    clock.now = 60
    assert cache.get("AAPL") is None


def test_cache_miss_returns_none():
    assert TTLCache(60).get("nothing") is None


def test_retry_succeeds_after_failures_and_backs_off():
    calls, sleeps = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("down")
        return "ok"

    result = call_with_retry(flaky, retries=3, base_delay=0.5, retry_on=(ConnectionError,), sleep=sleeps.append)
    assert result == "ok"
    assert len(calls) == 3
    assert sleeps == [0.5, 1.0]  # exponential: 0.5, then 1.0


def test_retry_gives_up_after_limit():
    calls = []

    def always_down():
        calls.append(1)
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        call_with_retry(always_down, retries=2, base_delay=0, retry_on=(ConnectionError,), sleep=lambda s: None)
    assert len(calls) == 3  # first try + 2 retries


def test_retry_does_not_retry_other_errors():
    calls = []

    def bad_input():
        calls.append(1)
        raise ValueError("bad")

    with pytest.raises(ValueError):
        call_with_retry(bad_input, retries=3, base_delay=0, retry_on=(ConnectionError,), sleep=lambda s: None)
    assert len(calls) == 1
