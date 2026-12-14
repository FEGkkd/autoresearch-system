"""arXiv API adapter (Atom feed). Docs: https://info.arxiv.org/help/api/user-manual.html"""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime
from typing import Any

from rae.core.text import normalize_ws
from rae.sources.base import FetchPage, RawPaper
from rae.sources.http import CachedHttp

NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom",
      "os": "http://a9.com/-/spec/opensearch/1.1/"}
API = "https://export.arxiv.org/api/query"
_ID = re.compile(r"arxiv\.org/abs/([^v\s]+)(v\d+)?$")


def parse_feed(xml_bytes: bytes) -> tuple[list[RawPaper], int | None]:
    root = ET.fromstring(xml_bytes)
    total_el = root.find("os:totalResults", NS)
    total = int(total_el.text) if total_el is not None and total_el.text else None
    out: list[RawPaper] = []
    for e in root.findall("a:entry", NS):
        id_url = (e.findtext("a:id", default="", namespaces=NS) or "").strip()
        m = _ID.search(id_url)
        if not m:
            continue  # error entries have no abs id
        aid = m.group(1)
        title = normalize_ws(e.findtext("a:title", default="", namespaces=NS))
        if not title:
            continue
        pub = e.findtext("a:published", default=None, namespaces=NS)
        pdate = datetime.fromisoformat(pub.replace("Z", "+00:00")).date() if pub else None
        pdf = None
        for link in e.findall("a:link", NS):
            if link.get("title") == "pdf":
                pdf = link.get("href")
        cats = [c.get("term") for c in e.findall("a:category", NS) if c.get("term")]
        out.append(
            RawPaper(
                source="arxiv",
                source_id=aid,
                arxiv_id=aid,
                title=title,
                abstract=normalize_ws(e.findtext("a:summary", default="", namespaces=NS)) or None,
                authors=[normalize_ws(a.findtext("a:name", default="", namespaces=NS))
                         for a in e.findall("a:author", NS)],
                published_date=pdate,
                doi=(e.findtext("arxiv:doi", default=None, namespaces=NS) or None),
                venue=e.findtext("arxiv:journal_ref", default=None, namespaces=NS),
                url=f"https://arxiv.org/abs/{aid}",
                pdf_url=pdf or f"https://arxiv.org/pdf/{aid}",
                extra={"categories": cats},
            )
        )
    return out, total


class ArxivSource:
    name = "arxiv"

    def __init__(self, http: CachedHttp | None = None, retry_sleep_s: float = 5.0) -> None:
        # arXiv asks for at most one request every 3 seconds.
        self.http = http or CachedHttp(min_interval_s=3.0)
        self.retry_sleep_s = retry_sleep_s

    empty_page_retries = 3

    def build_query(self, query: str, since: date | None, until: date | None = None) -> str:
        q = query
        if since or until:
            lo = f"{since:%Y%m%d}0000" if since else "199101010000"
            hi = f"{until:%Y%m%d}2359" if until else "299912312359"
            q = f"({q}) AND submittedDate:[{lo} TO {hi}]"
        return q

    def fetch_page(self, query: str, cursor: dict[str, Any] | None, page_size: int, since: date | None = None,
                   until: date | None = None) -> FetchPage:
        start = int((cursor or {}).get("start", 0))
        params = {
            "search_query": self.build_query(query, since, until),
            "start": start,
            "max_results": page_size,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        papers, total = parse_feed(self.http.get(API, params))
        # The arXiv API occasionally returns an empty page even though more results exist. Never treat that
        # as "exhausted": retry uncached a few times so that papers are not silently skipped.
        tries = 0
        while not papers and total is not None and start < total and tries < self.empty_page_retries:
            tries += 1
            time.sleep(self.retry_sleep_s * tries)
            papers, total = parse_feed(self.http.get(API, params, cache=False))
        nxt = start + len(papers)
        exhausted = (total is not None and nxt >= total) or (not papers and (total is None or start >= total))
        if not papers and not exhausted:
            raise RuntimeError(f"arXiv returned empty pages at start={start} of {total}; rerun to resume")
        return FetchPage(papers=papers, next_cursor=None if exhausted else {"start": nxt}, total=total)
