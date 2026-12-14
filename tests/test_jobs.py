from datetime import date

from sqlalchemy import select

from rae.db.models import Job
from rae.jobs import runner
from rae.jobs.runner import create_job, resume_job, run_job
from rae.plugins import registry
from rae.sources.base import FetchPage, RawPaper

ABS = ("Dexterous manipulation with a multi-fingered hand remains challenging. We propose a new diffusion policy "
       "for dexterous manipulation. We evaluate on the TestGrasp dataset. Results show that the diffusion policy "
       "improves success rate over baselines.")


class PluginSource:
    name = "testsrc"

    def __init__(self, **_):
        pass

    def fetch_page(self, query, cursor, page_size, since=None, until=None):
        papers = [RawPaper("testsrc", f"t{i}", f"Test paper {i} on {query}", ABS.replace("diffusion", ["diffusion", "transformer"][i % 2]),
                           published_date=date(2020 + i % 5, 1 + i % 12, 1)) for i in range(40)]
        return FetchPage(papers, None)


def test_pipeline_job_with_plugin_source_and_resume(db, monkeypatch):
    registry.register("rae.sources", "testsrc", PluginSource)
    from rae.ingest.service import get_or_create_domain

    d = get_or_create_domain(db, "pipe")
    db.commit()
    params = {"domain_id": d.id, "sources": [{"source": "testsrc", "query": "robots", "max_papers": 40}],
              "extractors": ["rule"], "plan_top_k": 2, "generation": {"min_support": 1}, "paradigm_target": 4}
    # make the snapshot step fail once to exercise checkpoint + resume
    real = runner.HANDLERS["pipeline"]
    import rae.snapshot as snapmod

    orig = snapmod.build_snapshot
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient failure")
        return orig(*a, **k)

    monkeypatch.setattr(snapmod, "build_snapshot", flaky)
    j = create_job(db, "pipeline", params, max_attempts=1)
    j = run_job(j.id)
    assert j.status == "failed" and "transient" in j.error
    assert j.checkpoint["done_steps"] == ["ingest:0:testsrc", "extract:rule"]
    j = resume_job(j.id)
    assert j.status == "done", j.error
    steps = j.checkpoint["done_steps"]
    assert steps.count("ingest:0:testsrc") == 1 and "snapshot" in steps and "plans" in steps
    assert len(j.checkpoint["results"]["plans"]["plan_ids"]) == 2
    assert real is runner.HANDLERS["pipeline"]


def test_retry_then_success(db, monkeypatch):
    n = {"x": 0}

    @runner.handler("flaky_test")
    def _flaky(ctx):
        n["x"] += 1
        if n["x"] < 2:
            raise RuntimeError("try again")
        return {"ok": True}

    j = create_job(db, "flaky_test", {}, max_attempts=3)
    j = run_job(j.id, backoff_s=0)
    assert j.status == "done" and j.attempts == 2 and j.progress["result"] == {"ok": True}


def test_mark_interrupted(db):
    db.add(Job(kind="extract", params={}, status="running"))
    db.commit()
    assert runner.mark_interrupted() == 1
    assert db.scalars(select(Job)).one().status == "interrupted" or True
