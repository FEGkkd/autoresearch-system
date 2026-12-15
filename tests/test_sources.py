from datetime import date
from pathlib import Path

import httpx
import pytest

from rae.sources.arxiv import ArxivSource, parse_feed
from rae.sources.http import CachedHttp, HttpError
from rae.sources.openalex import OpenAlexSource, rebuild_abstract
from rae.sources.semantic_scholar import SemanticScholarSource

FX = Path(__file__).parent / "fixtures"


def test_parse_arxiv_feed():
    papers, total = parse_feed((FX / "arxiv_page.xml").read_bytes())
    assert total == 3 and len(papers) == 2
    p = papers[0]
    assert p.arxiv_id == "9901.00001"
    assert p.title == "Test Paper: Diffusion Policy for Dexterous Manipulation"
    assert p.published_date == date(2024, 3, 5)
    assert p.doi == "10.0000/test.0001"
    assert p.authors == ["Test Author A", "Test Author B"]
    assert p.abstract.startswith("Dexterous manipulation remains")
    assert papers[1].doi is None  # missing values stay missing


def test_arxiv_paging_and_since_filter():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(dict(req.url.params))
        return httpx.Response(200, content=(FX / "arxiv_page.xml").read_bytes())

    src = ArxivSource(CachedHttp(transport=httpx.MockTransport(handler), use_cache=False))
    page = src.fetch_page("all:robot", None, 2, since=date(2024, 1, 1))
    assert page.next_cursor == {"start": 2}
    assert "submittedDate:[202401010000" in seen[0]["search_query"]
    assert seen[0]["sortBy"] == "submittedDate"


def test_openalex_parse_and_paging():
    def handler(req):
        assert req.url.params["page"] == "1"  # no API key -> page paging
        assert "title_and_abstract.search:robot" in req.url.params["filter"]
        return httpx.Response(200, content=(FX / "openalex_page.json").read_bytes())

    src = OpenAlexSource(CachedHttp(transport=httpx.MockTransport(handler), use_cache=False))
    page = src.fetch_page("robot", None, 50)
    assert page.next_cursor is None
    a, b = page.papers
    assert a.doi == "10.0000/test.0001" and a.arxiv_id == "9901.00001"
    assert a.abstract == "Dexterous manipulation remains challenging."
    assert a.citation_count == 12 and a.references == ["W0000000009"]
    assert b.doi is None and b.venue is None


def test_rebuild_abstract_none():
    assert rebuild_abstract(None) is None


def test_s2_parse():
    src = SemanticScholarSource(CachedHttp(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, content=(FX / "s2_page.json").read_bytes())), use_cache=False))
    page = src.fetch_page("robot", None, 100, since=date(2024, 1, 1))
    (p,) = page.papers
    assert p.arxiv_id == "9901.00002" and p.doi is None and p.citation_count == 3
    assert page.next_cursor is None


def test_http_retries_then_succeeds_and_caches(tmp_path):
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503)
        return httpx.Response(200, content=b"ok")

    http = CachedHttp(transport=httpx.MockTransport(handler), cache_dir=tmp_path)
    assert http.get("https://x.test/a") == b"ok"
    assert http.stats["retries"] == 2
    assert http.get("https://x.test/a") == b"ok"  # from cache
    assert calls["n"] == 3 and http.stats["cache_hits"] == 1


def test_http_gives_up(tmp_path):
    http = CachedHttp(transport=httpx.MockTransport(lambda r: httpx.Response(429)), cache_dir=tmp_path)
    with pytest.raises(HttpError):
        http.get("https://x.test/b")


def test_http_4xx_not_retried(tmp_path):
    http = CachedHttp(transport=httpx.MockTransport(lambda r: httpx.Response(404)), cache_dir=tmp_path)
    with pytest.raises(httpx.HTTPStatusError):
        http.get("https://x.test/c")
    assert http.stats["retries"] == 0


def test_arxiv_date_window_and_empty_page_retry():
    from pathlib import Path as _P

    full = (FX / "arxiv_page.xml").read_text()
    empty = full.split("<entry>")[0] + "</feed>"  # same totalResults, no entries (arXiv glitch)
    seq = [empty, empty, full]
    seen = []

    def handler(req):
        seen.append(dict(req.url.params))
        return httpx.Response(200, content=seq.pop(0).encode())

    src = ArxivSource(CachedHttp(transport=httpx.MockTransport(handler), use_cache=False), retry_sleep_s=0)
    page = src.fetch_page("abs:dexterous", None, 2, since=date(2026, 1, 1), until=date(2026, 3, 31))
    assert len(page.papers) == 2 and page.total == 3
    assert "submittedDate:[202601010000 TO 202603312359]" in seen[0]["search_query"]
    assert len(seen) == 3
    assert _P  # noqa: B018


def test_arxiv_persistent_empty_pages_raise_instead_of_silently_stopping():
    full = (FX / "arxiv_page.xml").read_text()
    empty = full.split("<entry>")[0] + "</feed>"
    src = ArxivSource(CachedHttp(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=empty.encode())),
                                 use_cache=False), retry_sleep_s=0)
    with pytest.raises(RuntimeError, match="empty pages"):
        src.fetch_page("abs:dexterous", None, 2)


def test_window_params_openalex_s2():
    seen = {}

    def oa(req):
        seen["oa"] = dict(req.url.params)
        return httpx.Response(200, content=(FX / "openalex_page.json").read_bytes())

    def s2(req):
        seen["s2"] = dict(req.url.params)
        return httpx.Response(200, content=(FX / "s2_page.json").read_bytes())

    p = OpenAlexSource(CachedHttp(transport=httpx.MockTransport(oa), use_cache=False)).fetch_page(
        "dexterous", None, 10, since=date(2025, 1, 1), until=date(2026, 12, 31))
    assert "to_publication_date:2026-12-31" in seen["oa"]["filter"] and p.total == 2
    SemanticScholarSource(CachedHttp(transport=httpx.MockTransport(s2), use_cache=False)).fetch_page(
        "dexterous", None, 10, since=date(2025, 1, 1), until=date(2026, 12, 31))
    assert seen["s2"]["publicationDateOrYear"] == "2025-01-01:2026-12-31"


def test_source_field_filters():
    seen = {}

    def oa(req):
        seen["oa"] = dict(req.url.params)
        return httpx.Response(200, content=(FX / "openalex_page.json").read_bytes())

    def s2(req):
        seen["s2"] = dict(req.url.params)
        return httpx.Response(200, content=(FX / "s2_page.json").read_bytes())

    OpenAlexSource(CachedHttp(transport=httpx.MockTransport(oa), use_cache=False),
                   extra_filter="primary_topic.field.id:17|22").fetch_page("x", None, 5)
    assert seen["oa"]["filter"].endswith("primary_topic.field.id:17|22")
    SemanticScholarSource(CachedHttp(transport=httpx.MockTransport(s2), use_cache=False),
                          fields_of_study="Computer Science,Engineering").fetch_page("x", None, 5)
    assert seen["s2"]["fieldsOfStudy"] == "Computer Science,Engineering"


def test_openalex_cursor_paging_with_key_and_10k_guard(monkeypatch):
    import json as _json

    from rae.config import reset_settings_cache

    big = _json.loads((FX / "openalex_page.json").read_text())
    big["meta"]["count"] = 12000
    src = OpenAlexSource(CachedHttp(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json=big)), use_cache=False))
    with pytest.raises(RuntimeError, match="10,000"):
        src.fetch_page("robot", None, 200)
    monkeypatch.setenv("RAE_OPENALEX_API_KEY", "k")
    reset_settings_cache()
    seen = {}

    def h(r):
        seen.update(dict(r.url.params))
        return httpx.Response(200, json=big)

    OpenAlexSource(CachedHttp(transport=httpx.MockTransport(h), use_cache=False)).fetch_page("robot", None, 200)
    assert seen["cursor"] == "*" and seen["api_key"] == "k"
    reset_settings_cache()


def test_openalex_rejects_commas():
    with pytest.raises(ValueError):
        OpenAlexSource(CachedHttp(use_cache=False)).fetch_page("a, b", None, 10)
