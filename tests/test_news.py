import pytest
import requests

from src.data.news import NewsUnavailable, TavilyNewsClient, clean_title, parse_results

PAYLOAD = {"results": [
    {"title": "Apple earnings", "url": "https://www.example.com/a", "content": "Apple reported...", "published_date": "2026-12-01"},
    {"title": "No url here", "content": "skip me"},
    {"title": "Second", "url": "https://news.test/b", "content": "More"},
]}


class FakeResponse:
    def __init__(self, status=200, payload=None, bad_json=False):
        self.status_code, self._payload, self._bad = status, payload, bad_json

    def json(self):
        if self._bad:
            raise ValueError("not json")
        return self._payload


class FakePost:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def __call__(self, url, **kwargs):
        self.calls.append((url, kwargs))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def client(post, **kw):
    return TavilyNewsClient("tvly-SECRET", http_post=post, sleep=lambda s: None, **kw)


def test_parse_skips_items_without_url_and_limits_count():
    items = parse_results(PAYLOAD, max_results=1)
    assert len(items) == 1 and items[0].title == "Apple earnings" and items[0].domain == "example.com"


def test_parse_handles_garbage():
    assert parse_results({}, 5) == [] and parse_results(None, 5) == [] and parse_results({"results": None}, 5) == []


def test_search_sends_the_expected_request():
    post = FakePost(FakeResponse(200, PAYLOAD))
    items = client(post, max_results=5, days=7).search("Apple news")
    url, kwargs = post.calls[0]
    assert url.endswith("/search")
    assert kwargs["json"]["query"] == "Apple news" and kwargs["json"]["topic"] == "news"
    assert kwargs["json"]["time_range"] == "week"
    assert kwargs["headers"]["Authorization"] == "Bearer tvly-SECRET"
    assert len(items) == 2


def test_second_identical_search_uses_the_cache():
    post = FakePost(FakeResponse(200, PAYLOAD))
    c = client(post)
    c.search("Apple news")
    c.search("  apple NEWS ")
    assert len(post.calls) == 1


def test_transient_errors_are_retried_then_succeed():
    post = FakePost(requests.Timeout("slow"), FakeResponse(503), FakeResponse(200, PAYLOAD))
    assert len(client(post, max_retries=2).search("x")) == 2
    assert len(post.calls) == 3


def test_gives_up_after_retries_with_a_safe_message():
    post = FakePost(*[requests.ConnectionError("tvly-SECRET leaked?")] * 3)
    with pytest.raises(NewsUnavailable) as exc:
        client(post, max_retries=2).search("x")
    assert "SECRET" not in str(exc.value)


@pytest.mark.parametrize("status,fragment", [(401, "API key"), (403, "API key"), (429, "limit"), (432, "limit"), (400, "could not handle")])
def test_non_retryable_statuses_fail_fast(status, fragment):
    post = FakePost(FakeResponse(status))
    with pytest.raises(NewsUnavailable, match=fragment):
        client(post).search("x")
    assert len(post.calls) == 1


def test_unreadable_reply_and_empty_query():
    with pytest.raises(NewsUnavailable):
        client(FakePost(FakeResponse(200, bad_json=True))).search("x")
    with pytest.raises(NewsUnavailable):
        client(FakePost()).search("   ")


def test_clean_title_removes_stray_html_comments():
    assert clean_title("Outages Put Cybersecurity Back in the Spotlight<!-- --> - Barron's") == \
        "Outages Put Cybersecurity Back in the Spotlight - Barron's"
    assert parse_results({"results": [{"title": "<!-- -->", "url": "https://x.test"}]}, 5)[0].title == "Untitled"
