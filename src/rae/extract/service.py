"""Run extractors over a domain's papers (incremental, parallel, resumable)."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from rae.core.text import canonical_key
from rae.db.models import Concept, DomainPaper, Element, Paper, PaperExtraction
from rae.extract.schema import ExtractedElement, Extractor, PaperText
from rae.plugins import registry

log = logging.getLogger(__name__)


class ConceptIndex:
    """In-memory cache over the concepts table (type, key) -> id."""

    def __init__(self, s: Session) -> None:
        self.s = s
        self.ids: dict[tuple[str, str], int] = {
            (c.type, c.name): c.id for c in s.scalars(select(Concept)).all()
        }

    def get_or_create(self, type_: str, surface: str, hint: str | None = None) -> int | None:
        key = hint or canonical_key(surface)
        if not key or len(key) < 2:
            return None
        k = (type_, key)
        if k in self.ids:
            return self.ids[k]
        disp = hint or surface.strip()
        if disp.istitle():  # "Diffusion Policy" (from a title) -> "diffusion policy"; keeps "DexNet", "RL"
            disp = disp.lower()
        c = Concept(type=type_, name=key, display_name=disp[:255], aliases=[surface])
        self.s.add(c)
        self.s.flush()
        self.ids[k] = c.id
        return c.id


def _pending_papers(s: Session, domain_id: int, extractor: Extractor, limit: int | None) -> list[Paper]:
    done = select(PaperExtraction.paper_id).where(
        PaperExtraction.extractor == extractor.name, PaperExtraction.extractor_version == extractor.version
    )
    q = (
        select(Paper)
        .join(DomainPaper, DomainPaper.paper_id == Paper.id)
        .where(DomainPaper.domain_id == domain_id, Paper.id.not_in(done))
        .order_by(Paper.id)
    )
    if limit:
        q = q.limit(limit)
    return list(s.scalars(q).all())


def run_extraction(s: Session, domain_id: int, extractor: str | Extractor = "rule", limit: int | None = None,
                   workers: int = 4, batch_size: int = 50, extractor_kwargs: dict[str, Any] | None = None) -> dict[str, int]:
    ex: Extractor = (
        registry.get("rae.extractors", extractor)(**(extractor_kwargs or {})) if isinstance(extractor, str) else extractor
    )
    papers = _pending_papers(s, domain_id, ex, limit)
    concepts = ConceptIndex(s)
    stats = {"papers": 0, "elements": 0, "failed": 0}

    def work(p: PaperText) -> tuple[int, list[ExtractedElement] | None, str | None]:
        try:
            return p.paper_id, ex.extract(p), None
        except Exception as e:  # recorded per paper; the run continues
            return p.paper_id, None, f"{type(e).__name__}: {e}"

    for i in range(0, len(papers), batch_size):
        batch = papers[i : i + batch_size]
        texts = [PaperText(p.id, p.title, p.abstract, p.fulltext if p.fulltext_status == "ok" else None) for p in batch]
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            results = list(pool.map(work, texts))
        for pid, els, err in results:
            if els is None:
                s.add(PaperExtraction(paper_id=pid, extractor=ex.name, extractor_version=ex.version,
                                      status="failed", error=err))
                stats["failed"] += 1
                continue
            for e in els:
                cid = None if e.type == "conclusion" else concepts.get_or_create(e.type, e.text, e.canonical_hint)
                s.add(Element(paper_id=pid, concept_id=cid, type=e.type, text=e.text[:512], evidence=e.evidence,
                              field=e.field, char_start=e.char_start, char_end=e.char_end, polarity=e.polarity,
                              confidence=e.confidence, extractor=ex.name, extractor_version=ex.version))
            s.add(PaperExtraction(paper_id=pid, extractor=ex.name, extractor_version=ex.version,
                                  n_elements=len(els), rejected_unverified=getattr(ex, "rejected_by_paper", {}).get(pid, 0)))
            stats["papers"] += 1
            stats["elements"] += len(els)
        s.commit()  # checkpoint per batch
    log.info("extraction %s: %s", ex.name, stats)
    return stats
