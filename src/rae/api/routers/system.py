from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from rae import __version__
from rae.api.deps import executor, get_db, get_or_404
from rae.api.schemas import JobOut
from rae.config import get_settings
from rae.db.models import Job, LLMCall
from rae.plugins import registry

router = APIRouter(tags=["system"])


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.get("/info")
def info(s: Session = Depends(get_db)) -> dict:
    st = get_settings()
    spent = s.scalar(select(func.coalesce(func.sum(LLMCall.cost_usd), 0.0)))
    return {
        "version": __version__, "mode": st.mode,
        "mode_banner": "DEMO MODE: synthetic data is enabled and labelled [DEMO]" if st.mode == "demo" else
                       "REAL MODE: only source-backed data",
        "llm": {"provider": st.llm_provider, "model": st.llm_model if st.llm_provider != "none" else None,
                "budget_usd_per_job": st.llm_budget_usd, "total_spent_usd": float(spent)},
        "plugins": {g: registry.available(g) for g in ("rae.sources", "rae.extractors", "rae.llm_providers")},
    }


@router.get("/jobs", response_model=list[JobOut])
def list_jobs(limit: int = 50, s: Session = Depends(get_db)) -> list[JobOut]:
    return [JobOut.model_validate(j) for j in s.scalars(select(Job).order_by(Job.id.desc()).limit(limit))]


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: int, s: Session = Depends(get_db)) -> JobOut:
    return JobOut.model_validate(get_or_404(s, Job, job_id))


@router.post("/jobs/{job_id}/resume", response_model=JobOut)
def resume(job_id: int, s: Session = Depends(get_db)) -> JobOut:
    j = get_or_404(s, Job, job_id)
    executor().submit(j.id, resume=True)
    return JobOut.model_validate(j)


@router.get("/llm/usage")
def llm_usage(s: Session = Depends(get_db)) -> list[dict]:
    rows = s.execute(select(LLMCall.purpose, LLMCall.model, func.count(), func.sum(LLMCall.input_tokens),
                            func.sum(LLMCall.output_tokens), func.sum(LLMCall.cost_usd))
                     .group_by(LLMCall.purpose, LLMCall.model)).all()
    return [{"purpose": r[0], "model": r[1], "calls": r[2], "input_tokens": r[3], "output_tokens": r[4],
             "cost_usd": r[5]} for r in rows]
