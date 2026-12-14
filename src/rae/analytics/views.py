"""Analytical views: research-field map, paradigm graph, gap matrix, leaderboard, trends."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from rae.core.corpus import CONCEPT_TYPES, CorpusView
from rae.db.models import PaperParadigm, Paradigm, Snapshot, Topic


def _view(s: Session, snapshot_id: int) -> tuple[Snapshot, CorpusView]:
    snap = s.get(Snapshot, snapshot_id)
    if snap is None:
        raise ValueError("snapshot not found")
    return snap, CorpusView.load(s, snap.domain_id, cutoff=snap.cutoff_date)


def field_map(s: Session, snapshot_id: int, per_type: int = 40) -> dict:
    """Concept nodes with 2-D coordinates from an SVD of the concept x paper incidence matrix."""
    _, v = _view(s, snapshot_id)
    cids = []
    for t in CONCEPT_TYPES:
        cids += v.concepts_of_type(t)[:per_type]
    if len(cids) < 3:
        return {"nodes": []}
    A = v.incidence_matrix(cids)
    k = min(2, A.shape[1] - 1, A.shape[0] - 1)
    xy = TruncatedSVD(n_components=k, random_state=0).fit_transform(A) if k >= 2 else np.zeros((len(cids), 2))
    return {"nodes": [{"concept_id": c, "name": v.name(c), "type": v.type_of(c), "support": v.support[c],
                       "x": float(xy[i, 0]), "y": float(xy[i, 1])} for i, c in enumerate(cids)]}


def paradigm_graph(s: Session, snapshot_id: int, sim_threshold: float = 0.3) -> dict:
    pars = list(s.scalars(select(Paradigm).where(Paradigm.snapshot_id == snapshot_id, Paradigm.status == "active")))
    nodes = [{"id": p.id, "label": p.label, "level": p.level, "size": p.size, "parent_id": p.parent_id,
              "top_terms": p.top_terms, "signature": p.signature, "representative_paper_ids": p.representative_paper_ids}
             for p in pars]
    edges = [{"source": p.parent_id, "target": p.id, "type": "contains"} for p in pars if p.parent_id]
    leaves = [p for p in pars if p.level == 1]
    sets = {p.id: {x["concept_id"] for vals in (p.signature or {}).values() for x in vals} for p in leaves}
    for i, a in enumerate(leaves):
        for b in leaves[i + 1 :]:
            inter = len(sets[a.id] & sets[b.id])
            union = len(sets[a.id] | sets[b.id]) or 1
            if inter / union >= sim_threshold:
                edges.append({"source": a.id, "target": b.id, "type": "similar", "jaccard": inter / union})
    return {"nodes": nodes, "edges": edges}


def gap_matrix(s: Session, snapshot_id: int, rows: str = "method", cols: str = "problem", top: int = 20) -> dict:
    _, v = _view(s, snapshot_id)
    R, C = v.concepts_of_type(rows)[:top], v.concepts_of_type(cols)[:top]
    M = v.incidence(R, C) if R and C else np.zeros((0, 0))
    exp = (np.array([v.support[r] for r in R])[:, None] * np.array([v.support[c] for c in C])[None, :]
           / max(1, len(v.papers))) if R and C else M
    return {
        "rows": [{"concept_id": r, "name": v.name(r), "support": v.support[r]} for r in R],
        "cols": [{"concept_id": c, "name": v.name(c), "support": v.support[c]} for c in C],
        "counts": M.astype(int).tolist(),
        "expected_if_independent": np.round(exp, 2).tolist(),
        "note": "cells with 0 observed but high expected count are candidate gaps",
    }


def leaderboard(s: Session, snapshot_id: int, limit: int = 50, kind: str | None = None,
                sort: str = "rank") -> list[dict]:
    """``rank`` (default) is the de-duplicated, diversified order; ``total_score`` is the raw score order."""
    q = select(Topic).where(Topic.snapshot_id == snapshot_id, Topic.duplicate_of.is_(None), Topic.tier >= 2)
    if kind:
        q = q.where(Topic.kind == kind)
    col = {"total_score": Topic.total_score.desc(), "confidence": Topic.confidence.desc(),
           "pareto": Topic.pareto_rank.asc(), "rank": Topic.rank.asc().nulls_last()}.get(sort, Topic.rank.asc().nulls_last())
    return [{"id": t.id, "rank": t.rank, "pareto_rank": t.pareto_rank, "kind": t.kind, "title": t.title,
             "total_score": t.total_score, "confidence": t.confidence, "scores": t.scores, "tier": t.tier,
             "llm_verdict": (t.llm_review or {}).get("verdict")}
            for t in s.scalars(q.order_by(col).limit(limit))]


def trends(s: Session, domain_id: int, type_: str = "method", top: int = 15, cutoff=None) -> dict:
    v = CorpusView.load(s, domain_id, cutoff=cutoff)
    years = v.years
    out = []
    for c in v.concepts_of_type(type_)[:200]:
        yc = v.yearly_counts(c)
        series = [yc.get(y, 0) for y in years]
        tot_year = [sum(1 for p in v.papers.values() if p.year == y) or 1 for y in years]
        share = [a / b for a, b in zip(series, tot_year, strict=True)]
        slope = float(np.polyfit(range(len(share)), share, 1)[0]) if len(share) >= 3 else 0.0
        out.append({"concept_id": c, "name": v.name(c), "support": v.support[c], "counts": series, "share_slope": slope})
    out.sort(key=lambda x: -x["share_slope"])
    return {"years": years, "rising": out[:top], "declining": out[::-1][:top]}


def paradigm_papers(s: Session, paradigm_id: int, limit: int = 50) -> list[int]:
    return list(s.scalars(select(PaperParadigm.paper_id).where(PaperParadigm.paradigm_id == paradigm_id)
                          .order_by(PaperParadigm.weight.desc()).limit(limit)))


def coverage(s: Session, domain_id: int, top_venues: int = 40) -> dict:
    """How complete is the corpus? Papers per month / source / venue, abstract and extraction coverage."""
    from collections import Counter

    from rae.db.models import DomainPaper, Paper, PaperExtraction, PaperSource

    pids = select(DomainPaper.paper_id).where(DomainPaper.domain_id == domain_id, DomainPaper.excluded.is_(None))
    rows = s.execute(select(Paper.id, Paper.published_date, Paper.venue, Paper.abstract.is_not(None))
                     .where(Paper.id.in_(pids))).all()
    months = Counter(r[1].strftime("%Y-%m") for r in rows if r[1])
    venues = Counter((r[2] or "(none / preprint only)") for r in rows)
    sources = Counter(x for (x,) in s.execute(select(PaperSource.source).where(PaperSource.paper_id.in_(pids))))
    multi = s.execute(select(PaperSource.paper_id).where(PaperSource.paper_id.in_(pids))
                      .group_by(PaperSource.paper_id).having(func.count(func.distinct(PaperSource.source)) > 1)).all()
    extracted = s.scalar(select(func.count(func.distinct(PaperExtraction.paper_id))).where(PaperExtraction.paper_id.in_(pids)))
    excluded = dict(s.execute(select(DomainPaper.excluded, func.count()).where(
        DomainPaper.domain_id == domain_id, DomainPaper.excluded.is_not(None)).group_by(DomainPaper.excluded)).all())
    return {
        "papers": len(rows),
        "excluded_by_relevance_rule": excluded,
        "with_abstract": sum(1 for r in rows if r[3]),
        "extracted": extracted,
        "per_month": dict(sorted(months.items())),
        "per_source_hits": dict(sources),
        "found_in_multiple_sources": len(multi),
        "top_venues": dict(venues.most_common(top_venues)),
    }
