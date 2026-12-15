"""Command-line interface: ``rae --help``."""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any

import typer

from rae.config import get_settings
from rae.db.session import init_db, session_scope

app = typer.Typer(help="Research Alpha Engine", no_args_is_help=True)
demo_app = typer.Typer(help="Synthetic demo data (requires RAE_MODE=demo)")
jobs_app = typer.Typer(help="Persistent jobs")
app.add_typer(demo_app, name="demo")
app.add_typer(jobs_app, name="jobs")


def _print(x: Any) -> None:
    typer.echo(json.dumps(x, indent=2, ensure_ascii=False, default=str))


def _domain_id(s, domain: str) -> int:
    from sqlalchemy import select

    from rae.db.models import Domain

    d = s.get(Domain, int(domain)) if domain.isdigit() else s.scalars(select(Domain).where(Domain.name == domain)).first()
    if d is None:
        raise typer.BadParameter(f"domain '{domain}' not found (create it with `rae domain-add`)")
    return d.id


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


@app.command("init-db")
def init_db_cmd() -> None:
    """Apply database migrations."""
    init_db()
    typer.echo(f"database ready: {get_settings().database_url}")


@app.command("domain-add")
def domain_add(name: str, description: str = "", query: list[str] = typer.Option([], help="source=query")) -> None:
    from rae.ingest.service import get_or_create_domain

    init_db()
    qs = dict(q.split("=", 1) for q in query)
    with session_scope() as s:
        d = get_or_create_domain(s, name, description or None, qs)
        _print({"id": d.id, "name": d.name, "queries": d.queries})


@app.command()
def ingest(domain: str, source: str = "arxiv", query: str = typer.Option(..., "--query", "-q"),
           max_papers: int = 200, mode: str = "backfill", page_size: int = 100,
           since: str | None = typer.Option(None, help="YYYY-MM-DD, publication window start"),
           until: str | None = typer.Option(None, help="YYYY-MM-DD, publication window end (inclusive)"),
           opt: list[str] = typer.Option([], help="source option key=value, e.g. extra_filter=primary_topic.field.id:17|22 "
                                                  "(openalex) or fields_of_study=Computer Science,Engineering (s2)")) -> None:
    """Fetch papers from a real source (arxiv | openalex | semantic_scholar). Re-running resumes."""
    from rae.db.models import Domain
    from rae.ingest.service import ingest as do_ingest

    init_db()
    with session_scope() as s:
        st = do_ingest(s, s.get(Domain, _domain_id(s, domain)), source, query, max_papers, mode, page_size,
                       adapter_kwargs=dict(o.split("=", 1) for o in opt) or None,
                       since=date.fromisoformat(since) if since else None,
                       until=date.fromisoformat(until) if until else None)
        out = dict(st.__dict__)
        if st.source_total is not None:
            out["coverage_note"] = f"source reports {st.source_total} hits for this query/window; fetched {st.fetched}"
        _print(out)


@app.command("domain-relevance")
def domain_relevance(domain: str, any_term: list[str] = typer.Option([], "--any", help="paper must match one"),
                     context: list[str] = typer.Option([], help="and one of these (optional)"),
                     exclude: list[str] = typer.Option([], help="and none of these"),
                     strong: list[str] = typer.Option([], help="unambiguous terms that skip the context check"),
                     apply: bool = typer.Option(False, help="re-evaluate existing papers (exclude / restore)"),
                     dry_run: bool = False, examples: int = 10,
                     relink_all: bool = typer.Option(False, help="clear every exclusion and stop")) -> None:
    """Set the domain's relevance rule (applied at ingest). --apply re-checks papers already ingested:
    off-topic ones are marked excluded (never deleted) and ones that pass a looser rule are restored."""
    from rae.db.models import Domain
    from rae.ingest import service as ing

    with session_scope() as s:
        d = s.get(Domain, _domain_id(s, domain))
        if relink_all:
            _print({"restored": ing.relink_all(s, d)})
            return
        if not any_term:
            raise typer.BadParameter("give at least one --any term")
        ing.set_relevance(s, d, any_term, context, exclude, strong)
        out = {"relevance": d.queries["_relevance"]}
        if apply or dry_run:
            out["applied"] = ing.apply_relevance(s, d, dry_run=dry_run, examples=examples)
        _print(out)


@app.command()
def coverage(domain: str) -> None:
    """Corpus coverage: papers per month, per source, per venue."""
    from rae.analytics.views import coverage as cov

    with session_scope() as s:
        _print(cov(s, _domain_id(s, domain)))


@app.command()
def fulltext(limit: int = 20) -> None:
    """Download and parse open-access PDFs (needs `pip install .[fulltext]`)."""
    from rae.ingest.fulltext import fetch_fulltext

    init_db()
    with session_scope() as s:
        _print(fetch_fulltext(s, limit=limit))


@app.command()
def extract(domain: str, extractor: str = "rule", limit: int | None = None, workers: int = 4) -> None:
    from rae.extract.service import run_extraction

    init_db()
    with session_scope() as s:
        _print(run_extraction(s, _domain_id(s, domain), extractor, limit, workers))


@app.command()
def snapshot(domain: str, cutoff: str | None = None, paradigms: int = 40, min_support: int = 3,
             max_pair_cooc: int = 0, max_candidates: int = 200_000, weight_profile: str | None = None,
             include_demo: bool = False,
             max_near_cooc: int = typer.Option(2, help="novelty gate; -1 disables it")) -> None:
    """Build paradigms, knowledge graph, findings and scored topics."""
    from rae.snapshot import build_snapshot
    from rae.topics.generate import GenerationConfig

    init_db()
    with session_scope() as s:
        snap = build_snapshot(s, _domain_id(s, domain), cutoff=date.fromisoformat(cutoff) if cutoff else None,
                              paradigm_target=paradigms, weight_profile=weight_profile, include_demo=include_demo,
                              gen=GenerationConfig(min_support=min_support, max_pair_cooc=max_pair_cooc,
                                                   max_candidates=max_candidates,
                                                   max_near_cooc=None if max_near_cooc < 0 else max_near_cooc))
        _print({"snapshot_id": snap.id, "stats": snap.stats})


@app.command()
def topics(snapshot_id: int, limit: int = 20, kind: str | None = None) -> None:
    from rae.analytics.views import leaderboard

    with session_scope() as s:
        for t in leaderboard(s, snapshot_id, limit, kind):
            typer.echo(f"{t['rank']:>4}  {t['total_score']:.3f}  conf={t['confidence']:.2f}  [{t['kind']}] {t['title']}")


@app.command()
def paradigms(snapshot_id: int) -> None:
    from sqlalchemy import select

    from rae.db.models import Paradigm

    with session_scope() as s:
        for p in s.scalars(select(Paradigm).where(Paradigm.snapshot_id == snapshot_id, Paradigm.status == "active")
                           .order_by(Paradigm.level, Paradigm.size.desc())):
            typer.echo(f"{'  ' * p.level}[{p.id}] {p.label}  (n={p.size})  {', '.join(p.top_terms[:5])}")


@app.command()
def plan(topic_id: int, llm: bool = False) -> None:
    from rae.planning.plan import make_plan

    with session_scope() as s:
        _print(make_plan(s, topic_id, use_llm=llm).content)


@app.command()
def review(snapshot_id: int, top_k: int = 10, budget_usd: float | None = None) -> None:
    """LLM deep review of the top-k topics (needs RAE_LLM_PROVIDER)."""
    from rae.llm.client import LLMClient
    from rae.scoring.llm_review import review_top

    with session_scope() as s:
        _print(review_top(s, snapshot_id, top_k, LLMClient(budget_usd=budget_usd)))


@app.command("review-export")
def review_export(snapshot_id: int, out: Path = typer.Option(..., "--out"), top_k: int = 200) -> None:
    """Write the top-k ranked topics with their evidence as JSON lines, for an offline reviewer."""
    from rae.scoring.llm_review import export_for_review

    with session_scope() as s:
        recs = export_for_review(s, snapshot_id, top_k)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    _print({"exported": len(recs), "file": str(out)})


@app.command("review-import")
def review_import(path: Path, reviewer: str = typer.Option(..., help="who reviewed, e.g. 'claude (chat review)'"),
                  snapshot: int | None = typer.Option(None, help="carry verdicts over to this (newer) snapshot by "
                                                                 "matching kind and component names"),
                  rerank: bool = True) -> None:
    """Import verdicts (JSON lines: topic_id, verdict promising|uncertain|weak, coherent, issues, note) and
    re-rank: topics judged weak or incoherent move behind the others (nothing is deleted)."""
    from rae.db.models import Topic
    from rae.scoring.llm_review import import_reviews
    from rae.topics.dedup import dedup_and_rank

    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    with session_scope() as s:
        res = import_reviews(s, recs, reviewer, snapshot_id=snapshot)
        if rerank and recs:
            sid = snapshot
            if sid is None:
                t = s.get(Topic, int(recs[0]["topic_id"]))
                sid = t.snapshot_id if t is not None else None
            if sid is not None:
                res["rerank"] = dedup_and_rank(s, sid)
                s.commit()
        _print(res)


@app.command()
def backtest(domain: str, cutoff: list[str] = typer.Option(..., help="YYYY-MM-DD; repeat for rolling"),
             horizon_days: int = 730, min_support: int = 3, weight_profile: str | None = None,
             include_demo: bool = False, calibrate: bool = False) -> None:
    """Time-slice backtest (no information on/after the cutoff is used)."""
    from rae.backtest.runner import calibrate_from_backtests, run_backtest
    from rae.topics.generate import GenerationConfig

    init_db()
    with session_scope() as s:
        did = _domain_id(s, domain)
        runs = []
        for c in cutoff:
            r = run_backtest(s, did, date.fromisoformat(c), horizon_days, gen=GenerationConfig(min_support=min_support),
                             weight_profile=weight_profile, include_demo=include_demo)
            m = r.metrics
            runs.append(r.id)
            _print({"backtest_id": r.id, "cutoff": c, "status": r.status, **m})
        if calibrate:
            wp = calibrate_from_backtests(s, runs)
            _print({"weight_profile": wp.name, "weights": wp.weights})


@app.command("outcome-add")
def outcome_add(title: str, status: str, topic_id: int | None = None, summary: str | None = None,
                failure_reason: str | None = None, cost_hours: float | None = None, cost_usd: float | None = None) -> None:
    from rae.outcomes.service import record_outcome

    init_db()
    with session_scope() as s:
        o = record_outcome(s, title, status, topic_id, result_summary=summary, failure_reason=failure_reason,
                           cost_hours=cost_hours, cost_usd=cost_usd)
        _print({"id": o.id})


@app.command()
def calibrate(name: str | None = None,
              from_backtests: list[int] = typer.Option([], "--from-backtest",
                                                        help="backtest id; repeat. Default: recorded outcomes")) -> None:
    """Refit score weights from recorded real outcomes, or from finished backtests (--from-backtest)."""
    from rae.backtest.runner import calibrate_from_backtests
    from rae.outcomes.service import calibrate_from_outcomes

    with session_scope() as s:
        if from_backtests:
            wp = calibrate_from_backtests(s, list(from_backtests), name)
        else:
            wp = calibrate_from_outcomes(s, name or "calibrated_outcomes")
        _print({"name": wp.name, "weights": wp.weights, "notes": wp.notes})


@app.command()
def pipeline(domain: str, source: list[str] = typer.Option(["arxiv"]), query: str = typer.Option(..., "-q"),
             max_papers: int = 300, extractor: list[str] = typer.Option(["rule"]), plan_top_k: int = 5,
             review_top_k: int = 0, min_support: int = 3, paradigms: int = 40, fulltext: bool = False) -> None:
    """End-to-end run as a resumable job: ingest -> extract -> snapshot -> [review] -> plans."""
    from rae.ingest.service import get_or_create_domain
    from rae.jobs.runner import create_job, run_job

    init_db()
    with session_scope() as s:
        did = get_or_create_domain(s, domain).id
        j = create_job(s, "pipeline", {
            "domain_id": did, "sources": [{"source": x, "query": query, "max_papers": max_papers} for x in source],
            "extractors": extractor, "plan_top_k": plan_top_k, "review_top_k": review_top_k, "fulltext": fulltext,
            "paradigm_target": paradigms, "generation": {"min_support": min_support}})
    typer.echo(f"job {j.id} started (resume with `rae jobs resume {j.id}` if interrupted)")
    j = run_job(j.id)
    _print({"job_id": j.id, "status": j.status, "error": j.error, "result": (j.progress or {}).get("result")})


@jobs_app.command("list")
def jobs_list(limit: int = 20) -> None:
    from sqlalchemy import select

    from rae.db.models import Job

    with session_scope() as s:
        for j in s.scalars(select(Job).order_by(Job.id.desc()).limit(limit)):
            typer.echo(f"{j.id:>5} {j.kind:<10} {j.status:<12} attempts={j.attempts} cost=${j.cost_usd:.4f} "
                       f"steps={j.checkpoint.get('done_steps', [])}")


@jobs_app.command("resume")
def jobs_resume(job_id: int) -> None:
    from rae.jobs.runner import resume_job

    j = resume_job(job_id)
    _print({"job_id": j.id, "status": j.status, "error": j.error})


@demo_app.command("seed")
def demo_seed(n_per_year: int = 60) -> None:
    """Load the SYNTHETIC demo corpus (clearly labelled) and run extraction."""
    if get_settings().mode != "demo":
        raise typer.BadParameter("demo data is disabled in real mode; set RAE_MODE=demo")
    from rae.demo.data import seed_demo
    from rae.extract.service import run_extraction

    init_db()
    with session_scope() as s:
        d, st = seed_demo(s, n_per_year)
        ex = run_extraction(s, d.id, "rule")
        _print({"domain_id": d.id, "domain": d.name, "ingest": st.__dict__, "extract": ex,
                "warning": "SYNTHETIC DEMO DATA - not real papers"})


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run("rae.api.app:app", host=host, port=port)


if __name__ == "__main__":
    app()
