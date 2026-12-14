"""Ingestion: page through a source, de-duplicate, upsert, checkpoint the cursor after every page."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from rae.db.models import Domain, DomainPaper, IngestCursor, Paper, PaperSource
from rae.ingest.dedup import find_duplicate, merge_into, new_paper
from rae.plugins import registry
from rae.sources.base import RawPaper, SourceAdapter

log = logging.getLogger(__name__)


@dataclass
class Relevance:
    """Keep a paper only if its title/abstract matches an ``any`` term, at least one ``context`` term (if
    given), and no ``exclude`` term. A ``strong`` term is unambiguous on its own ("dexterous", "Allegro
    hand"): it admits a paper without the context check. Terms are case-insensitive and matched on word
    boundaries; a hyphen may follow a match ("robotic hand-object"), and a trailing ``*`` is a prefix
    wildcard (``manipulat*``)."""

    any: list[str] = field(default_factory=list)
    context: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)
    strong: list[str] = field(default_factory=list)

    @staticmethod
    def _rx(terms: list[str]):
        import re

        if not terms:
            return None
        def one(t: str) -> str:
            body = re.escape(t[:-1] if t.endswith("*") else t).replace(r"\ ", r"[\s\-]+")  # "robotic hand" ~ "Robotic-Hand"
            return body + (r"\w*" if t.endswith("*") else "")

        parts = [one(t) for t in terms]
        return re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)", re.I)

    def __post_init__(self) -> None:
        self._any, self._ctx, self._exc = self._rx(self.any), self._rx(self.context), self._rx(self.exclude)
        self._strong = self._rx(self.strong)

    def reason(self, title: str, abstract: str | None) -> str | None:
        """None if the paper is relevant, otherwise why not: ``excluded``, ``no_any`` or ``no_context``."""
        text = f"{title} {abstract or ''}"
        if self._exc and self._exc.search(text):
            return "excluded"
        if self._strong and self._strong.search(text):
            return None
        if self._any and not self._any.search(text):
            return "no_any"
        if self._ctx and not self._ctx.search(text):
            return "no_context"
        return None

    def ok(self, title: str, abstract: str | None) -> bool:
        return self.reason(title, abstract) is None

    @classmethod
    def from_domain(cls, d: Domain) -> Relevance | None:
        r = (d.queries or {}).get("_relevance")
        return cls(**r) if r else None


@dataclass
class IngestStats:
    fetched: int = 0
    inserted: int = 0
    merged: int = 0
    linked: int = 0
    skipped_no_abstract: int = 0
    skipped_offtopic: int = 0
    pages: int = 0
    source_total: int | None = None  # hits the source reports for this query/window (coverage check)
    errors: list[str] = field(default_factory=list)


def get_or_create_domain(s: Session, name: str, description: str | None = None,
                         queries: dict[str, str] | None = None, is_demo: bool = False) -> Domain:
    d = s.scalars(select(Domain).where(Domain.name == name)).first()
    if d is None:
        d = Domain(name=name, description=description, queries=queries or {}, is_demo=is_demo)
        s.add(d)
        s.flush()
    elif queries:
        d.queries = {**(d.queries or {}), **queries}
    return d


def upsert_paper(s: Session, domain: Domain, rp: RawPaper, stats: IngestStats, is_demo: bool = False,
                 excluded: str | None = None) -> Paper:
    p = find_duplicate(s, rp)
    if p is None:
        p = new_paper(rp, is_demo=is_demo)
        s.add(p)
        s.flush()
        stats.inserted += 1
    else:
        if merge_into(p, rp):
            stats.merged += 1
    if rp.source_id and not s.scalars(
        select(PaperSource).where(PaperSource.source == rp.source, PaperSource.source_id == rp.source_id)
    ).first():
        s.add(PaperSource(paper_id=p.id, source=rp.source, source_id=rp.source_id))
    link = s.scalars(
        select(DomainPaper).where(DomainPaper.domain_id == domain.id, DomainPaper.paper_id == p.id)
    ).first()
    if link is None:
        s.add(DomainPaper(domain_id=domain.id, paper_id=p.id, excluded=excluded))
        if excluded is None:
            stats.linked += 1
    else:
        link.excluded = excluded
    return p


def ingest(
    s: Session,
    domain: Domain,
    source: str | SourceAdapter,
    query: str,
    max_papers: int = 200,
    mode: str = "backfill",
    page_size: int = 100,
    require_abstract: bool = True,
    adapter_kwargs: dict[str, Any] | None = None,
    since: date | None = None,
    until: date | None = None,
) -> IngestStats:
    """``backfill`` resumes from the stored cursor; ``update`` fetches papers newer than the latest seen
    date (with a 3-day overlap that de-duplication absorbs). ``since``/``until`` restrict a backfill to a
    publication window; each (query, window) keeps its own cursor."""
    adapter: SourceAdapter = (
        registry.get("rae.sources", source)(**(adapter_kwargs or {})) if isinstance(source, str) else source
    )
    key = query if not (since or until) else f"{query} @[{since or ''}..{until or ''}]"
    if adapter_kwargs:
        key += " " + ",".join(f"{k}={v}" for k, v in sorted(adapter_kwargs.items()) if k != "http")
    cur = s.scalars(
        select(IngestCursor).where(
            IngestCursor.domain_id == domain.id, IngestCursor.source == adapter.name, IngestCursor.query == key
        )
    ).first()
    if cur is None:
        cur = IngestCursor(domain_id=domain.id, source=adapter.name, query=key, state={})
        s.add(cur)
        s.flush()
    state = dict(cur.state or {})
    if mode == "update":
        if state.get("latest_date"):
            since = max(since or date.min, date.fromisoformat(state["latest_date"]) - timedelta(days=3))
        cursor = None
    else:
        if state.get("backfill_done"):
            log.info("backfill for %s/%s already complete; use mode=update", adapter.name, query)
            return IngestStats()
        cursor = state.get("backfill_cursor")

    stats = IngestStats()
    relevance = Relevance.from_domain(domain)
    latest = date.fromisoformat(state["latest_date"]) if state.get("latest_date") else None
    while stats.fetched < max_papers:
        page = adapter.fetch_page(query, cursor, min(page_size, max_papers - stats.fetched), since=since, until=until)
        stats.pages += 1
        if page.total is not None:
            stats.source_total = page.total
            state["source_total"] = page.total
        if not page.papers:
            if mode == "backfill":
                state["backfill_done"] = True
            break
        consumed_all = True
        for i, rp in enumerate(page.papers):
            if stats.fetched >= max_papers:
                consumed_all = i == len(page.papers)
                break
            stats.fetched += 1
            if require_abstract and not rp.abstract:
                stats.skipped_no_abstract += 1
                continue
            why = relevance.reason(rp.title, rp.abstract) if relevance else None
            if why:
                stats.skipped_offtopic += 1
            # off-topic papers are stored as excluded links so a looser rule can recover them without a refetch
            upsert_paper(s, domain, rp, stats, excluded=why)
            if rp.published_date and (latest is None or rp.published_date > latest):
                latest = rp.published_date
        if mode == "backfill":
            # Only advance past a page that was fully consumed; otherwise re-fetch it next time (dedup absorbs).
            if consumed_all:
                state["backfill_cursor"] = page.next_cursor
                if page.next_cursor is None:
                    state["backfill_done"] = True
        if latest:
            state["latest_date"] = latest.isoformat()
        cur.state = dict(state)  # new object so SQLAlchemy sees the JSON change
        s.commit()  # checkpoint
        if page.next_cursor is None or not consumed_all:
            break
        cursor = page.next_cursor
    cur.state = dict(state)
    s.commit()
    log.info("ingest %s %r: %s", adapter.name, query, stats)
    return stats


def set_relevance(s: Session, domain: Domain, any_terms: list[str], context: list[str] | None = None,
                  exclude: list[str] | None = None, strong: list[str] | None = None) -> None:
    domain.queries = {**(domain.queries or {}),
                      "_relevance": {"any": any_terms, "context": context or [], "exclude": exclude or [],
                                     "strong": strong or []}}
    s.commit()


def apply_relevance(s: Session, domain: Domain, dry_run: bool = False, examples: int = 0) -> dict:
    """Re-evaluate every link of the domain (active and excluded) against its relevance rule. Off-topic
    papers are marked excluded, never deleted, and papers that pass a loosened rule are restored."""
    from collections import Counter

    rel = Relevance.from_domain(domain)
    if rel is None:
        raise ValueError("domain has no relevance rule; set one first")
    links = s.execute(select(DomainPaper, Paper.title, Paper.abstract).join(Paper, Paper.id == DomainPaper.paper_id)
                      .where(DomainPaper.domain_id == domain.id)).all()
    reasons: Counter = Counter()
    restored = newly_excluded = 0
    ex: dict[str, list[str]] = {}
    for dp, title, abstract in links:
        why = rel.reason(title, abstract)
        if why:
            reasons[why] += 1
            if dp.excluded is None:
                newly_excluded += 1
                if len(ex.setdefault(why, [])) < examples:
                    ex[why].append(title)
        elif dp.excluded is not None:
            restored += 1
            if len(ex.setdefault("restored", [])) < examples:
                ex["restored"].append(title)
        if not dry_run:
            dp.excluded = why
    if not dry_run:
        s.commit()
    off = sum(reasons.values())
    out = {"checked": len(links), "offtopic": off, "kept": len(links) - off, "by_reason": dict(reasons),
           "newly_excluded": newly_excluded, "restored": restored, "dry_run": dry_run}
    if examples:
        out["examples"] = ex
    return out


def relink_all(s: Session, domain: Domain) -> int:
    """Clear every exclusion of the domain (undo all pruning)."""
    n = 0
    for dp in s.scalars(select(DomainPaper).where(DomainPaper.domain_id == domain.id,
                                                  DomainPaper.excluded.is_not(None))):
        dp.excluded = None
        n += 1
    s.commit()
    return n
