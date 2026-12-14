from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from rae.api.deps import get_db, get_or_404
from rae.api.routers.corpus import launch
from rae.api.schemas import BacktestIn, JobOut, OutcomeIn, WeightsIn
from rae.db.models import BacktestRun, Domain, Outcome, WeightProfile
from rae.scoring.features import DEFAULT_WEIGHTS, DIMENSIONS

router = APIRouter(tags=["evaluation"])


@router.post("/domains/{domain_id}/backtests", response_model=JobOut)
def backtest(domain_id: int, body: BacktestIn, sync: bool = False, s: Session = Depends(get_db)) -> JobOut:
    get_or_404(s, Domain, domain_id)
    return launch(s, "backtest", {"domain_id": domain_id, **body.model_dump(mode="json")}, sync)


@router.get("/backtests")
def list_backtests(domain_id: int | None = None, s: Session = Depends(get_db)) -> list[dict]:
    q = select(BacktestRun).order_by(BacktestRun.id.desc())
    if domain_id:
        q = q.where(BacktestRun.domain_id == domain_id)
    return [backtest_out(r) for r in s.scalars(q)]


def backtest_out(r: BacktestRun) -> dict:
    return {"id": r.id, "domain_id": r.domain_id, "snapshot_id": r.snapshot_id, "cutoff_date": r.cutoff_date,
            "horizon_days": r.horizon_days, "status": r.status, "params": r.params, "metrics": r.metrics}


@router.get("/backtests/{run_id}")
def get_backtest(run_id: int, s: Session = Depends(get_db)) -> dict:
    return backtest_out(get_or_404(s, BacktestRun, run_id))


@router.post("/backtests/calibrate")
def calibrate_backtests(run_ids: list[int], name: str | None = None, s: Session = Depends(get_db)) -> dict:
    from rae.backtest.runner import calibrate_from_backtests

    try:
        wp = calibrate_from_backtests(s, run_ids, name)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"name": wp.name, "weights": wp.weights, "notes": wp.notes}


@router.get("/weight-profiles")
def weight_profiles(s: Session = Depends(get_db)) -> list[dict]:
    out = [{"name": "default", "weights": DEFAULT_WEIGHTS, "source": "builtin"}]
    out += [{"name": w.name, "weights": w.weights, "source": w.source, "notes": w.notes}
            for w in s.scalars(select(WeightProfile))]
    return out


@router.post("/weight-profiles", status_code=201)
def save_weights(body: WeightsIn, s: Session = Depends(get_db)) -> dict:
    bad = set(body.weights) - set(DIMENSIONS)
    if bad:
        raise HTTPException(400, f"unknown dimensions {sorted(bad)}; valid: {DIMENSIONS}")
    wp = s.scalars(select(WeightProfile).where(WeightProfile.name == body.name)).first()
    if wp:
        wp.weights, wp.notes, wp.source = body.weights, body.notes, "manual"
    else:
        wp = WeightProfile(name=body.name, weights=body.weights, notes=body.notes, source="manual")
        s.add(wp)
    s.commit()
    return {"name": wp.name, "weights": wp.weights}


@router.post("/outcomes", status_code=201)
def add_outcome(body: OutcomeIn, s: Session = Depends(get_db)) -> dict:
    from rae.outcomes.service import record_outcome

    data = body.model_dump()
    try:
        o = record_outcome(s, data.pop("title"), data.pop("status"), data.pop("topic_id"), **data)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"id": o.id, "status": o.status}


@router.get("/outcomes")
def list_outcomes(s: Session = Depends(get_db)) -> dict:
    from rae.outcomes.service import outcome_summary

    rows = [{"id": o.id, "topic_id": o.topic_id, "title": o.title, "status": o.status, "result_summary": o.result_summary,
             "failure_reason": o.failure_reason, "cost_hours": o.cost_hours, "cost_usd": o.cost_usd,
             "compute_hours": o.compute_hours, "evidence_url": o.evidence_url, "recorded_at": o.recorded_at}
            for o in s.scalars(select(Outcome).order_by(Outcome.id.desc()))]
    return {"summary": outcome_summary(s), "outcomes": rows}


@router.post("/outcomes/calibrate")
def calibrate_outcomes(name: str = "calibrated_outcomes", min_n: int = 8, s: Session = Depends(get_db)) -> dict:
    from rae.outcomes.service import calibrate_from_outcomes

    try:
        wp = calibrate_from_outcomes(s, name, min_n)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"name": wp.name, "weights": wp.weights, "notes": wp.notes}
