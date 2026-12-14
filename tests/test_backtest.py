from datetime import date

import numpy as np
import pytest
from sqlalchemy import select

from rae.backtest.metrics import auc, ndcg_at_k, precision_at_k
from rae.backtest.runner import calibrate_from_backtests, run_backtest
from rae.core.corpus import CorpusView, LeakageError
from rae.db.models import Paper, Topic
from rae.extract.service import run_extraction
from rae.ingest.service import IngestStats, upsert_paper
from rae.sources.base import RawPaper


def test_view_excludes_future_and_hides_citations(db, demo_domain):
    db.query(Paper).update({Paper.citation_count: 99})
    db.commit()
    v = CorpusView.load(db, demo_domain.id, cutoff=date(2021, 1, 1))
    assert v.papers and all(p.published_date < date(2021, 1, 1) for p in v.papers.values())
    assert all(p.citation_count is None for p in v.papers.values())
    live = CorpusView.load(db, demo_domain.id)
    assert any(p.citation_count == 99 for p in live.papers.values())


def test_leak_assertion_trips():
    from rae.core.corpus import PaperRow

    v = CorpusView(1, date(2020, 1, 1), {1: PaperRow(1, "t", None, date(2020, 1, 1), 2020, None, None, False)}, [], {})
    with pytest.raises(LeakageError):
        v.assert_no_leak()


def test_future_only_concept_never_leaks_into_backtest(db, demo_domain):
    # a paper AFTER the cutoff introduces a brand-new method; it must not appear in the backtest snapshot
    upsert_paper(db, demo_domain, RawPaper(
        "demo", "demo:future", "[DEMO] Zylophonic Policy for Cloth Folding",
        "We propose a new zylophonic policy for cloth folding. Results show that the zylophonic policy "
        "improves success rate over baselines.", published_date=date(2023, 6, 1)), IngestStats(), is_demo=True)
    db.commit()
    run_extraction(db, demo_domain.id, "rule")
    run = run_backtest(db, demo_domain.id, date(2022, 1, 1), horizon_days=730)
    assert run.status == "done"
    lc = run.metrics["leakage_checks"]
    assert lc["train_strictly_before_cutoff"] and lc["train_max_date"] < "2022-01-01"
    names = {c["name"] for t in db.scalars(select(Topic).where(Topic.snapshot_id == run.snapshot_id))
             for c in t.components}
    assert not any("zylophonic" in n for n in names)
    # but the live snapshot does see it
    from rae.snapshot import build_snapshot
    from rae.topics.generate import GenerationConfig

    live = build_snapshot(db, demo_domain.id, paradigm_target=5, gen=GenerationConfig(min_support=1))
    names = {c["name"] for t in db.scalars(select(Topic).where(Topic.snapshot_id == live.id)) for c in t.components}
    assert any("zylophonic" in n for n in names)


def test_backtest_metrics_and_calibration(db, demo_domain):
    run = run_backtest(db, demo_domain.id, date(2021, 1, 1), horizon_days=1095)
    m = run.metrics
    assert m["n_candidates"] > 0 and 0 <= m["base_rate"] <= 1
    for name in ("model", "popularity", "novelty_only", "random"):
        assert 0 <= m[name]["p@10"] <= 1
    t = db.scalars(select(Topic).where(Topic.snapshot_id == run.snapshot_id, Topic.duplicate_of.is_(None),
                                      Topic.tier >= 2).limit(1)).one()
    assert "backtest_outcome" in t.evidence
    if 0 < m["n_realised"] < m["n_candidates"]:
        wp = calibrate_from_backtests(db, [run.id])
        assert abs(sum(wp.weights.values()) - 1) < 1e-9


def test_metric_functions():
    y = np.array([1, 0, 1, 0])
    order = np.array([0, 2, 1, 3])
    assert precision_at_k(order, y, 2) == 1.0
    assert ndcg_at_k(order, y, 2) == pytest.approx(1.0)
    assert auc(np.array([0.9, 0.1, 0.8, 0.2]), y) == 1.0
    assert auc(np.array([0.5, 0.5, 0.5, 0.5]), y) == 0.5
    assert auc(np.array([1.0]), np.array([1])) is None


def test_stratified_auc_removes_popularity_signal():
    from rae.backtest.metrics import stratified_auc

    rng = np.random.default_rng(0)
    pop = rng.random(2000)
    y = (rng.random(2000) < pop * 0.5).astype(float)  # outcome driven only by popularity
    assert auc(pop, y) > 0.65
    s = stratified_auc(pop, y, pop, n_bins=20)
    assert 0.4 < s < 0.6
