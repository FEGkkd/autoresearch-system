"""OpenAlex works adapter. Docs: https://docs.openalex.org/"""

from __future__ import annotations

from datetime import date
from typing import Any

from rae.config import get_settings
from rae.core.text import normalize_ws
from rae.sources.base import FetchPage, RawPaper
from rae.sources.http import CachedHttp

API = "https://api.openalex.org/works"


def rebuild_abstract(inv: dict[str, list[int]] | None) -> str | None:
    """OpenAlex ships abstracts as an inverted index; rebuild the original word order."""
    if not inv:
        return None
    pos: dict[int, str] = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos)) or None


def _short(oa_id: str | None) -> str | None:
    return oa_id.rsplit("/", 1)[-1] if oa_id else None


def parse_work(w: dict[str, Any]) -> RawPaper | None:
    title = normalize_ws(w.get("title") or w.get("display_name") or "")
    if not title:
        return None
    doi = w.get("doi")
    if doi:
        doi = doi.replace("https://doi.org/", "").lower()
    ids = w.get("ids") or {}
    arxiv_id = None
    for loc in w.get("locations") or []:
        lp = (loc or {}).get("landing_page_url") or ""
        if "arxiv.org/abs/" in lp:
            arxiv_id = lp.split("arxiv.org/abs/")[-1].split("v")[0]
    pl = w.get("primary_location") or {}
    src = pl.get("source") or {}
    best = w.get("best_oa_location") or {}
    pd = w.get("publication_date")
    return RawPaper(
        source="openalex",
        source_id=_short(w.get("id")) or "",
        openalex_id=_short(w.get("id")),
        title=title,
        abstract=rebuild_abstract(w.get("abstract_inverted_index")),
        authors=[(a.get("author") or {}).get("display_name", "") for a in w.get("authorships") or []],
        published_date=date.fromisoformat(pd) if pd else None,
        doi=doi,
        arxiv_id=arxiv_id,
        venue=src.get("display_name"),
        url=pl.get("landing_page_url") or w.get("id"),
        pdf_url=best.get("pdf_url") or pl.get("pdf_url"),
        citation_count=w.get("cited_by_count"),
        references=[_short(r) or "" for r in w.get("referenced_works") or []],
        extra={"mag": ids.get("mag"), "type": w.get("type")},
    )


class OpenAlexSource:
    name = "openalex"

    def __init__(self, http: CachedHttp | None = None, extra_filter: str | None = None) -> None:
        """``extra_filter``: raw OpenAlex filter appended to the query, e.g.
        ``primary_topic.field.id:17|22`` (Computer Science | Engineering)."""
        self.http = http or CachedHttp(min_interval_s=0.15)
        self.extra_filter = extra_filter

    def fetch_page(self, query: str, cursor: dict[str, Any] | None, page_size: int, since: date | None = None,
                   until: date | None = None) -> FetchPage:
        """``query`` is matched against title + abstract (``title_and_abstract.search``; supports AND / OR /
        NOT and "phrases", but no commas). OpenAlex requires an API key for cursor paging; without one we use
        ``page=`` paging, which OpenAlex caps at 10,000 results per query: split long windows if
        ``total`` exceeds that."""
        s = get_settings()
        if "," in query:
            raise ValueError("OpenAlex filter queries cannot contain commas; use OR")
        filters = ["has_abstract:true", f"title_and_abstract.search:{query}"]
        if since:
            filters.append(f"from_publication_date:{since.isoformat()}")
        if until:
            filters.append(f"to_publication_date:{until.isoformat()}")
        if self.extra_filter:
            filters.append(self.extra_filter)
        per_page = min(page_size, 200)
        params: dict[str, Any] = {"filter": ",".join(filters), "sort": "publication_date:desc", "per-page": per_page}
        if s.contact_email:
            params["mailto"] = s.contact_email
        use_cursor = bool(s.openalex_api_key)
        if use_cursor:
            params["api_key"] = s.openalex_api_key
            params["cursor"] = (cursor or {}).get("cursor", "*")
        else:
            page_no = int((cursor or {}).get("page", 1))
            params["page"] = page_no
        data = self.http.get_json(API, params)
        papers = [p for p in (parse_work(w) for w in data.get("results", [])) if p]
        total = (data.get("meta") or {}).get("count")
        if not use_cursor and total and total > 10_000:
            raise RuntimeError(f"OpenAlex window has {total} hits; page paging stops at 10,000, so papers would be "
                               "missed. Split the date window or set RAE_OPENALEX_API_KEY.")
        if use_cursor:
            nxt = (data.get("meta") or {}).get("next_cursor")
            next_cursor = {"cursor": nxt} if nxt and papers else None
        else:
            reachable = min(total or 0, 10_000)
            done = not papers or page_no * per_page >= reachable
            next_cursor = None if done else {"page": page_no + 1}
        return FetchPage(papers=papers, next_cursor=next_cursor, total=total)
