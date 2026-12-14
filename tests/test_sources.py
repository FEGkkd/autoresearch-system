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
        assert req.url.params["cursor"] == "*"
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
