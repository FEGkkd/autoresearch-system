"""Persistent jobs: checkpoints, resume after crash, retries with backoff, background execution, cost tracking.

Every handler is idempotent at step granularity and records finished steps in ``job.checkpoint`` so that
``resume`` skips work already done (ingestion additionally resumes from its per-query cursor, extraction
from per-paper markers)."""

from __future__ import annotations

import logging
import time
import traceback
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import date
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from rae.db.base import utcnow
from rae.db.models import Job
from rae.db.session import session_scope

log = logging.getLogger(__name__)
HANDLERS: dict[str, Callable[[JobContext], dict]] = {}


class JobContext:
    def __init__(self, job_id: int) -> None:
        self.job_id = job_id
        with session_scope() as s:
            j = s.get(Job, job_id)
            self.params: dict[str, Any] = dict(j.params or {})
            self.checkpoint: dict[str, Any] = dict(j.checkpoint or {})
        self.cost_usd = 0.0

    def done(self, step: str) -> bool:
        return step in self.checkpoint.get("done_steps", [])

    def mark(self, step: str, result: Any = None) -> None:
        self.checkpoint.setdefault("done_steps", []).append(step)
        if result is not None:
            self.checkpoint.setdefault("results", {})[step] = result
        self._save()

    def progress(self, **kw: Any) -> None:
        with session_scope() as s:
            j = s.get(Job, self.job_id)
            j.progress = {**(j.progress or {}), **kw}

    def _save(self) -> None:
        with session_scope() as s:
            j = s.get(Job, self.job_id)
            j.checkpoint = dict(self.checkpoint)
            j.cost_usd = (j.cost_usd or 0) + self.cost_usd
            self.cost_usd = 0.0


def handler(kind: str) -> Callable:
    def deco(fn: Callable[[JobContext], dict]) -> Callable[[JobContext], dict]:
        HANDLERS[kind] = fn
        return fn

    return deco


def create_job(s: Session, kind: str, params: dict[str, Any], max_attempts: int = 3) -> Job:
    if kind not in HANDLERS:
        raise ValueError(f"unknown job kind {kind}; known: {sorted(HANDLERS)}")
    j = Job(kind=kind, params=params, max_attempts=max_attempts, status="pending")
    s.add(j)
    s.commit()
    return j


def run_job(job_id: int, backoff_s: float = 2.0) -> Job:
    while True:
        with session_scope() as s:
            j = s.get(Job, job_id)
            if j.status == "done":
                return j
            j.status, j.attempts, j.started_at, j.error = "running", j.attempts + 1, utcnow(), None
            kind, attempt, max_attempts = j.kind, j.attempts, j.max_attempts
        ctx = JobContext(job_id)
        try:
            result = HANDLERS[kind](ctx)
            ctx._save()
            with session_scope() as s:
                j = s.get(Job, job_id)
                j.status, j.finished_at = "done", utcnow()
                j.progress = {**(j.progress or {}), "result": result}
                return j
        except Exception as e:
            ctx._save()
            tb = traceback.format_exc(limit=5)
            log.error("job %s (%s) attempt %d failed: %s", job_id, kind, attempt, e)
            with session_scope() as s:
                j = s.get(Job, job_id)
                j.error = f"{type(e).__name__}: {e}\n{tb}"
                if attempt >= max_attempts or isinstance(e, (ValueError, KeyError)):
                    j.status, j.finished_at = "failed", utcnow()
                    return j
                j.status = "retrying"
            time.sleep(backoff_s * 2 ** (attempt - 1))


def resume_job(job_id: int) -> Job:
    with session_scope() as s:
        j = s.get(Job, job_id)
        if j is None:
            raise ValueError("job not found")
        if j.status == "done":
            return j
        j.status, j.attempts = "pending", 0
    return run_job(job_id)


def mark_interrupted() -> int:
    """Call at startup: jobs left 'running' by a dead process become 'interrupted' (resumable)."""
    with session_scope() as s:
        rows = list(s.scalars(select(Job).where(Job.status.in_(["running", "retrying"]))))
        for j in rows:
            j.status = "interrupted"
        return len(rows)


class Executor:
    def __init__(self, workers: int = 2) -> None:
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rae-job")
        self.futures: dict[int, Future] = {}

    def submit(self, job_id: int, resume: bool = False) -> None:
        self.futures[job_id] = self.pool.submit(resume_job if resume else run_job, job_id)


def _d(x: str | None) -> date | None:
    return date.fromisoformat(x) if x else None


# --------------------------------------------------------------------------- handlers


@handler("ingest")
def _ingest(ctx: JobContext) -> dict:
    from rae.db.models import Domain
    from rae.ingest.service import ingest

    p = ctx.params
    with session_scope() as s:
        st = ingest(s, s.get(Domain, p["domain_id"]), p["source"], p["query"], p.get("max_papers", 200),
                    p.get("mode", "backfill"), p.get("page_size", 100), since=_d(p.get("since")),
                    until=_d(p.get("until")))
    return st.__dict__


@handler("extract")
def _extract(ctx: JobContext) -> dict:
    from rae.extract.service import run_extraction

    p = ctx.params
    with session_scope() as s:
        return run_extraction(s, p["domain_id"], p.get("extractor", "rule"), p.get("limit"), p.get("workers", 4))


@handler("fulltext")
def _fulltext(ctx: JobContext) -> dict:
    from rae.ingest.fulltext import fetch_fulltext

    with session_scope() as s:
        return fetch_fulltext(s, limit=ctx.params.get("limit", 50))


@handler("snapshot")
def _snapshot(ctx: JobContext) -> dict:
    from rae.snapshot import build_snapshot
    from rae.topics.generate import GenerationConfig

    p = ctx.params
    with session_scope() as s:
        snap = build_snapshot(s, p["domain_id"], cutoff=_d(p.get("cutoff")), paradigm_target=p.get("paradigm_target", 40),
                              gen=GenerationConfig(**p.get("generation", {})), weight_profile=p.get("weight_profile"),
                              include_demo=p.get("include_demo", True))
        return {"snapshot_id": snap.id, "stats": snap.stats}


@handler("backtest")
def _backtest(ctx: JobContext) -> dict:
    from rae.backtest.runner import run_backtest
    from rae.topics.generate import GenerationConfig

    p = ctx.params
    with session_scope() as s:
        r = run_backtest(s, p["domain_id"], _d(p["cutoff"]), p.get("horizon_days", 730),
                         gen=GenerationConfig(**p.get("generation", {})), weight_profile=p.get("weight_profile"),
                         include_demo=p.get("include_demo", True))
        return {"backtest_id": r.id, "status": r.status}


@handler("review")
def _review(ctx: JobContext) -> dict:
    from rae.llm.client import LLMClient
    from rae.scoring.llm_review import review_top

    p = ctx.params
    llm = LLMClient(job_id=ctx.job_id, budget_usd=p.get("budget_usd"))
    with session_scope() as s:
        out = review_top(s, p["snapshot_id"], p.get("top_k", 20), llm)
    ctx.cost_usd += llm.spent_usd
    return out


@handler("pipeline")
def _pipeline(ctx: JobContext) -> dict:
    """End-to-end: ingest (each source/query) -> [fulltext] -> extract -> snapshot -> [review] -> plans."""
    from rae.db.models import Domain
    from rae.extract.service import run_extraction
    from rae.ingest.service import ingest
    from rae.planning.plan import make_plan
    from rae.snapshot import build_snapshot
    from rae.topics.generate import GenerationConfig

    p = ctx.params
    did = p["domain_id"]
    for i, src in enumerate(p.get("sources", [])):
        step = f"ingest:{i}:{src['source']}"
        if ctx.done(step):
            continue
        ctx.progress(step=step)
        with session_scope() as s:
            st = ingest(s, s.get(Domain, did), src["source"], src["query"], src.get("max_papers", 200),
                        src.get("mode", "backfill"), since=_d(src.get("since")), until=_d(src.get("until")))
        ctx.mark(step, st.__dict__)
    if p.get("fulltext") and not ctx.done("fulltext"):
        from rae.ingest.fulltext import fetch_fulltext

        with session_scope() as s:
            ctx.mark("fulltext", fetch_fulltext(s, limit=p.get("fulltext_limit", 50)))
    for ex in p.get("extractors", ["rule"]):
        step = f"extract:{ex}"
        if ctx.done(step):
            continue
        ctx.progress(step=step)
        with session_scope() as s:
            ctx.mark(step, run_extraction(s, did, ex, p.get("extract_limit")))
    if not ctx.done("snapshot"):
        ctx.progress(step="snapshot")
        with session_scope() as s:
            snap = build_snapshot(s, did, paradigm_target=p.get("paradigm_target", 40),
                                  gen=GenerationConfig(**p.get("generation", {})),
                                  weight_profile=p.get("weight_profile"), include_demo=p.get("include_demo", False))
            ctx.mark("snapshot", {"snapshot_id": snap.id, "stats": snap.stats})
    snap_id = ctx.checkpoint["results"]["snapshot"]["snapshot_id"]
    if p.get("review_top_k") and not ctx.done("review"):
        from rae.llm.client import LLMClient
        from rae.scoring.llm_review import review_top

        llm = LLMClient(job_id=ctx.job_id, budget_usd=p.get("budget_usd"))
        with session_scope() as s:
            r = review_top(s, snap_id, p["review_top_k"], llm)
        ctx.cost_usd += llm.spent_usd
        ctx.mark("review", r)
    if p.get("plan_top_k") and not ctx.done("plans"):
        from rae.analytics.views import leaderboard

        with session_scope() as s:
            ids = [t["id"] for t in leaderboard(s, snap_id, limit=p["plan_top_k"])]
            plans = [make_plan(s, tid, use_llm=p.get("plan_llm", False)).id for tid in ids]
        ctx.mark("plans", {"plan_ids": plans})
    return {"snapshot_id": snap_id, "steps": ctx.checkpoint.get("done_steps", [])}
