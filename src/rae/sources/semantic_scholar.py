"""Semantic Scholar Academic Graph adapter (bulk search).
Docs: https://api.semanticscholar.org/api-docs/graph"""

from __future__ import annotations

from datetime import date
from typing import Any

from rae.config import get_settings
from rae.core.text import normalize_ws
from rae.sources.base import FetchPage, RawPaper
from rae.sources.http import CachedHttp

API = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
FIELDS = "paperId,externalIds,title,abstract,authors,year,publicationDate,venue,citationCount,openAccessPdf,url"


def parse_paper(p: dict[str, Any]) -> RawPaper | None:
    title = normalize_ws(p.get("title") or "")
    if not title or not p.get("paperId"):
        return None
    ext = p.get("externalIds") or {}
    pd = p.get("publicationDate")
    pdate = date.fromisoformat(pd) if pd else None
    return RawPaper(
        source="semantic_scholar",
        source_id=p["paperId"],
        s2_id=p["paperId"],
        title=title,
        abstract=normalize_ws(p.get("abstract") or "") or None,
        authors=[a.get("name", "") for a in p.get("authors") or []],
        published_date=pdate,
        doi=(ext.get("DOI") or "").lower() or None,
        arxiv_id=ext.get("ArXiv"),
        venue=p.get("venue") or None,
        url=p.get("url"),
        pdf_url=(p.get("openAccessPdf") or {}).get("url"),
        citation_count=p.get("citationCount"),
        extra={"year": p.get("year")},
    )


class SemanticScholarSource:
    name = "semantic_scholar"

    def __init__(self, http: CachedHttp | None = None, fields_of_study: str | None = None) -> None:
        """``fields_of_study``: e.g. ``Computer Science,Engineering`` to drop unrelated fields."""
        key = get_settings().semantic_scholar_api_key
        self.http = http or CachedHttp(min_interval_s=1.1, headers={"x-api-key": key} if key else None)
        self.fields_of_study = fields_of_study

    def fetch_page(self, query: str, cursor: dict[str, Any] | None, page_size: int, since: date | None = None,
                   until: date | None = None) -> FetchPage:
        """``query`` uses S2 bulk syntax: ``+`` AND, ``|`` OR, ``-`` NOT, "phrases", ``word*`` prefix."""
        params: dict[str, Any] = {"query": query, "fields": FIELDS, "sort": "publicationDate:desc"}
        if since or until:
            params["publicationDateOrYear"] = f"{since.isoformat() if since else ''}:{until.isoformat() if until else ''}"
        if self.fields_of_study:
            params["fieldsOfStudy"] = self.fields_of_study
        if cursor and cursor.get("token"):
            params["token"] = cursor["token"]
        data = self.http.get_json(API, params)
        papers = [p for p in (parse_paper(x) for x in data.get("data") or []) if p]  # bulk pages are fixed-size
        tok = data.get("token")
        return FetchPage(papers=papers, next_cursor={"token": tok} if tok and papers else None, total=data.get("total"))
