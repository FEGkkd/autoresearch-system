from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from rae.analytics import views
from rae.api.deps import get_db, get_or_404
from rae.api.routers.corpus import launch
from rae.api.schemas import JobOut, MergeIn, PlanIn, RescoreIn, ReviewIn, SnapshotIn
from rae.core.corpus import CorpusView
from rae.db.models import Domain, Element, Finding, Paper, Paradigm, ResearchPlan, Snapshot, Topic

router = APIRouter(tags=["analysis"])


@router.post("/domains/{domain_id}/snapshots", response_model=JobOut)
def build(domain_id: int, body: SnapshotIn, sync: bool = False, s: Session = Depends(get_db)) -> JobOut:
    get_or_404(s, Domain, domain_id)
    return launch(s, "snapshot", {"domain_id": domain_id, **body.model_dump(mode="json")}, sync)


@router.get("/domains/{domain_id}/snapshots")
def list_snapshots(domain_id: int, s: Session = Depends(get_db)) -> list[dict]:
    return [{"id": x.id, "kind": x.kind, "cutoff_date": x.cutoff_date, "status": x.status, "created_at": x.created_at,
             "stats": x.stats} for x in s.scalars(select(Snapshot).where(Snapshot.domain_id == domain_id)
                                                   .order_by(Snapshot.id.desc()))]


@router.get("/snapshots/{snapshot_id}")
def get_snapshot(snapshot_id: int, s: Session = Depends(get_db)) -> dict:
    x = get_or_404(s, Snapshot, snapshot_id)
    return {"id": x.id, "domain_id": x.domain_id, "kind": x.kind, "cutoff_date": x.cutoff_date, "status": x.status,
            "params": x.params, "stats": x.stats}


@router.get("/snapshots/{snapshot_id}/paradigms")
def paradigms(snapshot_id: int, s: Session = Depends(get_db)) -> list[dict]:
    return [{"id": p.id, "parent_id": p.parent_id, "level": p.level, "label": p.label, "size": p.size,
             "top_terms": p.top_terms, "signature": p.signature, "status": p.status,
             "representative_paper_ids": p.representative_paper_ids, "description": p.description}
            for p in s.scalars(select(Paradigm).where(Paradigm.snapshot_id == snapshot_id)
                               .order_by(Paradigm.level, Paradigm.size.desc()))]


def _view_for(s: Session, snapshot_id: int) -> CorpusView:
    snap = get_or_404(s, Snapshot, snapshot_id)
    return CorpusView.load(s, snap.domain_id, cutoff=snap.cutoff_date)


@router.post("/snapshots/{snapshot_id}/paradigms/merge")
def merge(snapshot_id: int, body: MergeIn, s: Session = Depends(get_db)) -> dict:
    from rae.paradigm.induce import merge_paradigms

    try:
        p = merge_paradigms(s, _view_for(s, snapshot_id), body.keep_id, body.merge_id)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    s.commit()
    return {"id": p.id, "label": p.label, "size": p.size}


@router.post("/paradigms/{paradigm_id}/split")
def split(paradigm_id: int, k: int = 2, s: Session = Depends(get_db)) -> list[dict]:
    from rae.paradigm.induce import split_paradigm

    p = get_or_404(s, Paradigm, paradigm_id)
    try:
        kids = split_paradigm(s, _view_for(s, p.snapshot_id), paradigm_id, k)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    s.commit()
    return [{"id": c.id, "label": c.label, "size": c.size} for c in kids]


@router.get("/paradigms/{paradigm_id}/papers")
def paradigm_papers(paradigm_id: int, limit: int = 50, s: Session = Depends(get_db)) -> list[dict]:
    return [{"id": p.id, "title": p.title, "year": p.year, "url": p.url, "is_demo": p.is_demo}
            for p in (s.get(Paper, i) for i in views.paradigm_papers(s, paradigm_id, limit))]


@router.get("/snapshots/{snapshot_id}/findings")
def findings(snapshot_id: int, kind: str | None = None, limit: int = 100, s: Session = Depends(get_db)) -> list[dict]:
    q = select(Finding).where(Finding.snapshot_id == snapshot_id)
    if kind:
        q = q.where(Finding.kind == kind)
    return [{"id": f.id, "kind": f.kind, "description": f.description, "concept_ids": f.concept_ids,
             "evidence": f.evidence, "strength": f.strength}
            for f in s.scalars(q.order_by(Finding.strength.desc()).limit(limit))]


@router.get("/snapshots/{snapshot_id}/topics")
def topics(snapshot_id: int, limit: int = Query(50, le=1000), offset: int = 0, kind: str | None = None,
           min_tier: int = 2, include_duplicates: bool = False, min_confidence: float = 0.0,
           sort: str = "rank", s: Session = Depends(get_db)) -> list[dict]:
    q = select(Topic).where(Topic.snapshot_id == snapshot_id, Topic.tier >= min_tier,
                            Topic.confidence >= min_confidence)
    if kind:
        q = q.where(Topic.kind == kind)
    if not include_duplicates:
        q = q.where(Topic.duplicate_of.is_(None))
    order = {"total_score": Topic.total_score.desc(), "confidence": Topic.confidence.desc(),
             "pareto": Topic.pareto_rank.asc(), "rank": Topic.rank.asc().nulls_last()}.get(sort, Topic.rank.asc().nulls_last())
    return [topic_out(t) for t in s.scalars(q.order_by(order, Topic.total_score.desc()).offset(offset).limit(limit))]


def topic_out(t: Topic) -> dict:
    return {"id": t.id, "rank": t.rank, "pareto_rank": t.pareto_rank, "kind": t.kind, "title": t.title,
            "statement": t.statement, "components": t.components, "tier": t.tier, "total_score": t.total_score,
            "confidence": t.confidence, "scores": t.scores, "features": t.features, "duplicate_of": t.duplicate_of,
            "paradigm_id": t.paradigm_id, "finding_id": t.finding_id, "llm_review": t.llm_review}


@router.get("/topics/{topic_id}")
def topic_detail(topic_id: int, s: Session = Depends(get_db)) -> dict:
    t = get_or_404(s, Topic, topic_id)
    out = topic_out(t)
    ev = []
    for cid, pids in (t.evidence or {}).get("component_papers", {}).items():
        for pid in pids:
            p = s.get(Paper, pid)
            q = s.scalars(select(Element).where(Element.paper_id == pid, Element.concept_id == int(cid)).limit(1)).first()
            ev.append({"concept_id": int(cid), "paper_id": pid, "title": p.title, "year": p.year, "url": p.url,
                       "is_demo": p.is_demo, "evidence_quote": q.evidence if q else None})
    out["evidence"] = ev
    out["extra_evidence"] = {k: v for k, v in (t.evidence or {}).items() if k != "component_papers"}
    out["plans"] = [{"id": p.id, "generator": p.generator, "created_at": p.created_at}
                    for p in s.scalars(select(ResearchPlan).where(ResearchPlan.topic_id == t.id))]
    return out


@router.post("/snapshots/{snapshot_id}/rescore")
def rescore(snapshot_id: int, body: RescoreIn, s: Session = Depends(get_db)) -> dict:
    from rae.snapshot import resolve_weights
    from rae.topics.dedup import rescore as do_rescore

    get_or_404(s, Snapshot, snapshot_id)
    w = body.weights or resolve_weights(s, body.weight_profile)
    n = do_rescore(s, snapshot_id, w)
    s.commit()
    return {"rescored": n, "weights": w}


@router.post("/snapshots/{snapshot_id}/review", response_model=JobOut)
def review(snapshot_id: int, body: ReviewIn, sync: bool = False, s: Session = Depends(get_db)) -> JobOut:
    get_or_404(s, Snapshot, snapshot_id)
    return launch(s, "review", {"snapshot_id": snapshot_id, **body.model_dump()}, sync)


@router.post("/topics/{topic_id}/plan")
def plan(topic_id: int, body: PlanIn, s: Session = Depends(get_db)) -> dict:
    from rae.planning.plan import make_plan

    get_or_404(s, Topic, topic_id)
    p = make_plan(s, topic_id, use_llm=body.use_llm)
    return {"id": p.id, "generator": p.generator, "content": p.content}


@router.get("/plans/{plan_id}")
def get_plan(plan_id: int, s: Session = Depends(get_db)) -> dict:
    p = get_or_404(s, ResearchPlan, plan_id)
    return {"id": p.id, "topic_id": p.topic_id, "generator": p.generator, "content": p.content}


@router.get("/snapshots/{snapshot_id}/map")
def field_map(snapshot_id: int, s: Session = Depends(get_db)) -> dict:
    return views.field_map(s, snapshot_id)


@router.get("/snapshots/{snapshot_id}/paradigm-graph")
def paradigm_graph(snapshot_id: int, s: Session = Depends(get_db)) -> dict:
    return views.paradigm_graph(s, snapshot_id)


@router.get("/snapshots/{snapshot_id}/gap-matrix")
def gap_matrix(snapshot_id: int, rows: str = "method", cols: str = "problem", top: int = 20,
               s: Session = Depends(get_db)) -> dict:
    return views.gap_matrix(s, snapshot_id, rows, cols, top)


@router.get("/snapshots/{snapshot_id}/leaderboard")
def leaderboard(snapshot_id: int, limit: int = 50, kind: str | None = None, sort: str = "rank",
                s: Session = Depends(get_db)) -> list[dict]:
    return views.leaderboard(s, snapshot_id, limit, kind, sort)


@router.get("/domains/{domain_id}/trends")
def trends(domain_id: int, type: str = "method", top: int = 15, cutoff: date | None = None,
           s: Session = Depends(get_db)) -> dict:
    return views.trends(s, domain_id, type, top, cutoff)
