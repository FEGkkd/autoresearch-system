"""Time-sliced, read-only corpus view: the leakage firewall.

Every analytical module (paradigms, graph, gaps, topics, scoring, backtest) reads data ONLY through a
``CorpusView``. With ``cutoff`` set, the view contains exclusively papers whose ``published_date`` is
strictly before the cutoff (papers with unknown dates are excluded), and it hides citation counts,
which are present-day values and would leak future information."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from functools import cached_property

import numpy as np
from scipy import sparse
from sqlalchemy import select
from sqlalchemy.orm import Session

from rae.db.models import Concept, DomainPaper, Element, Paper

CONCEPT_TYPES = ("object", "problem", "method", "theory", "variable", "dataset")


class LeakageError(AssertionError):
    pass


@dataclass(frozen=True)
class PaperRow:
    id: int
    title: str
    abstract: str | None
    published_date: date | None
    year: int | None
    url: str | None
    citation_count: int | None
    is_demo: bool


@dataclass(frozen=True)
class ElementRow:
    id: int
    paper_id: int
    type: str
    concept_id: int | None
    text: str
    evidence: str
    field: str
    char_start: int
    char_end: int
    polarity: int
    confidence: float


@dataclass
class CorpusView:
    domain_id: int
    cutoff: date | None
    papers: dict[int, PaperRow]
    elements: list[ElementRow]
    concepts: dict[int, tuple[str, str, str]]  # id -> (type, key, display)
    start: date | None = None  # optional lower bound (used for "future" windows in backtests)
    _cache: dict = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, s: Session, domain_id: int, cutoff: date | None = None, start: date | None = None,
             include_demo: bool = True, extractors: list[str] | None = None) -> CorpusView:
        q = (
            select(Paper.id, Paper.title, Paper.abstract, Paper.published_date, Paper.year, Paper.url,
                   Paper.citation_count, Paper.is_demo)
            .join(DomainPaper, DomainPaper.paper_id == Paper.id)
            .where(DomainPaper.domain_id == domain_id, DomainPaper.excluded.is_(None))
        )
        if cutoff is not None:
            q = q.where(Paper.published_date.is_not(None), Paper.published_date < cutoff)
        if start is not None:
            q = q.where(Paper.published_date.is_not(None), Paper.published_date >= start)
        if not include_demo:
            q = q.where(Paper.is_demo.is_(False))
        hide_citations = cutoff is not None
        papers = {
            r.id: PaperRow(r.id, r.title, r.abstract, r.published_date, r.year, r.url,
                           None if hide_citations else r.citation_count, r.is_demo)
            for r in s.execute(q)
        }
        eq = select(Element).where(Element.paper_id.in_(select(q.with_only_columns(Paper.id).subquery().c.id)))
        if extractors:
            eq = eq.where(Element.extractor.in_(extractors))
        # Only the most recent version of each extractor is used, so re-extracting with an improved extractor
        # replaces (not duplicates) earlier elements.
        from sqlalchemy import and_, func, or_

        from rae.db.models import PaperExtraction

        latest = s.execute(select(PaperExtraction.extractor, PaperExtraction.extractor_version,
                                  func.max(PaperExtraction.created_at))
                           .group_by(PaperExtraction.extractor, PaperExtraction.extractor_version)).all()
        best: dict[str, tuple] = {}
        for name, ver, ts in latest:
            if name not in best or (ts, ver) > (best[name][1], best[name][0]):
                best[name] = (ver, ts)
        if best:
            eq = eq.where(or_(*[and_(Element.extractor == n, Element.extractor_version == v) for n, (v, _) in best.items()]))
        elements = [
            ElementRow(e.id, e.paper_id, e.type, e.concept_id, e.text, e.evidence, e.field, e.char_start,
                       e.char_end, e.polarity, e.confidence)
            for e in s.scalars(eq)
        ]
        cids = {e.concept_id for e in elements if e.concept_id is not None}
        concepts: dict[int, tuple[str, str, str]] = {}
        ids = list(cids)
        for i in range(0, len(ids), 900):
            for c in s.scalars(select(Concept).where(Concept.id.in_(ids[i : i + 900]))):
                concepts[c.id] = (c.type, c.name, c.display_name)
        view = cls(domain_id, cutoff, papers, elements, concepts, start=start)
        view.assert_no_leak()
        return view

    def assert_no_leak(self) -> None:
        if self.cutoff is None:
            return
        for p in self.papers.values():
            if p.published_date is None or p.published_date >= self.cutoff:
                raise LeakageError(f"paper {p.id} dated {p.published_date} is not before cutoff {self.cutoff}")
            if p.citation_count is not None:
                raise LeakageError("citation counts must be hidden in time-sliced views")
        for e in self.elements:
            if e.paper_id not in self.papers:
                raise LeakageError(f"element {e.id} belongs to a paper outside the view")

    # ------------------------------------------------------------------ indexes
    @cached_property
    def paper_concepts(self) -> dict[int, set[int]]:
        out: dict[int, set[int]] = defaultdict(set)
        for e in self.elements:
            if e.concept_id is not None:
                out[e.paper_id].add(e.concept_id)
        return out

    @cached_property
    def concept_papers(self) -> dict[int, set[int]]:
        out: dict[int, set[int]] = defaultdict(set)
        for pid, cs in self.paper_concepts.items():
            for c in cs:
                out[c].add(pid)
        return out

    @cached_property
    def support(self) -> Counter:
        return Counter({c: len(ps) for c, ps in self.concept_papers.items()})

    def concepts_of_type(self, type_: str, min_support: int = 1) -> list[int]:
        return sorted(
            (c for c, (t, _, _) in self.concepts.items() if t == type_ and self.support[c] >= min_support),
            key=lambda c: (-self.support[c], c),
        )

    def name(self, cid: int) -> str:
        return self.concepts[cid][2] if cid in self.concepts else f"#{cid}"

    def type_of(self, cid: int) -> str:
        return self.concepts[cid][0]

    def cooc(self, *cids: int) -> set[int]:
        sets = [self.concept_papers.get(c, set()) for c in cids]
        return set.intersection(*sets) if sets else set()

    @cached_property
    def max_date(self) -> date | None:
        ds = [p.published_date for p in self.papers.values() if p.published_date]
        return max(ds) if ds else None

    @cached_property
    def span_days(self) -> int:
        """Days from the earliest dated paper to the reference date (cutoff, else latest paper)."""
        ds = [p.published_date for p in self.papers.values() if p.published_date]
        if not ds:
            return 0
        return max(1, ((self.cutoff or max(ds)) - min(ds)).days)

    @cached_property
    def years(self) -> list[int]:
        return sorted({p.year for p in self.papers.values() if p.year})

    def yearly_counts(self, cid: int) -> dict[int, int]:
        c: Counter = Counter()
        for pid in self.concept_papers.get(cid, ()):
            y = self.papers[pid].year
            if y:
                c[y] += 1
        return dict(sorted(c.items()))

    def recent_papers(self, days: int) -> set[int]:
        if not self.max_date:
            return set()
        ref = self.cutoff or self.max_date
        return {pid for pid, p in self.papers.items()
                if p.published_date and (ref - p.published_date).days <= days}

    @cached_property
    def _pid_index(self) -> dict[int, int]:
        return {pid: i for i, pid in enumerate(self.papers)}

    def incidence_matrix(self, cids: list[int]) -> sparse.csr_matrix:
        """Sparse |cids| x |papers| binary incidence matrix."""
        rows, cols = [], []
        for i, c in enumerate(cids):
            for pid in self.concept_papers.get(c, ()):
                rows.append(i)
                cols.append(self._pid_index[pid])
        data = np.ones(len(rows), dtype=np.float32)
        return sparse.csr_matrix((data, (rows, cols)), shape=(len(cids), len(self._pid_index)))

    # ------------------------------------------------------------------ raw-text mentions
    # Extraction keeps only a few spans per paper, so concept co-occurrence undercounts what papers
    # actually talk about. "Has anyone combined A and B?" is therefore also checked on the raw title +
    # abstract: a paper mentions a concept if any surface form of it (its key, or the key of any element
    # text linked to it in this view) occurs as a run of normalised tokens.

    @cached_property
    def _token_streams(self) -> dict[int, list[str]]:
        from rae.core.text import normalized_tokens

        return {pid: normalized_tokens(f"{p.title} . {p.abstract or ''}") for pid, p in self.papers.items()}

    @cached_property
    def surfaces(self) -> dict[int, set[str]]:
        from rae.core.text import canonical_key

        out: dict[int, set[str]] = {c: {k} for c, (_, k, _) in self.concepts.items() if k}
        for e in self.elements:
            if e.concept_id is not None and e.concept_id in out:
                k = canonical_key(e.text)
                if k:
                    out[e.concept_id].add(k)
        return out

    def mention_papers(self, cids: list[int], extra: dict[int, set[str]] | None = None) -> dict[int, set[int]]:
        """Papers whose title/abstract mention each concept (union with the papers it was extracted from).
        ``extra`` adds surface forms, e.g. names of concepts known only from another view."""
        cache = self._cache.setdefault("mentions", {})
        used = self._cache.setdefault("mention_surfaces", {})
        want = {c: self.surfaces.get(c, set()) | (extra or {}).get(c, set()) for c in cids}
        todo = [c for c in cids if c not in cache or not want[c] <= used[c]]
        if todo:
            index: dict[str, list[int]] = {}
            for c in todo:
                used[c] = want[c] | used.get(c, set())
                for sf in used[c]:
                    if len(sf) >= 2:
                        index.setdefault(sf, []).append(c)
            maxn = min(6, max((len(k.split()) for k in index), default=0))
            found: dict[int, set[int]] = {c: set(self.concept_papers.get(c, ())) for c in todo}
            for pid, toks in self._token_streams.items():
                for n in range(1, maxn + 1):
                    for i in range(len(toks) - n + 1):
                        hit = index.get(" ".join(toks[i:i + n]) if n > 1 else toks[i])
                        if hit:
                            for c in hit:
                                found[c].add(pid)
            cache.update(found)
        return {c: cache[c] for c in cids}

    def mention_matrix(self, cids: list[int]) -> sparse.csr_matrix:
        """Sparse |cids| x |papers| binary matrix of raw-text mentions."""
        m = self.mention_papers(cids)
        rows, cols = [], []
        for i, c in enumerate(cids):
            for pid in m[c]:
                rows.append(i)
                cols.append(self._pid_index[pid])
        return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                                 shape=(len(cids), len(self._pid_index)))

    def incidence(self, rows: list[int], cols: list[int]) -> np.ndarray:
        """Dense co-occurrence count matrix |rows| x |cols| (number of papers containing both)."""
        return np.asarray((self.incidence_matrix(rows) @ self.incidence_matrix(cols).T).todense())

    @property
    def extraction_coverage(self) -> float:
        if not self.papers:
            return 0.0
        return len(self.paper_concepts) / len(self.papers)
