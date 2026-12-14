import numpy as np
from sqlalchemy import select

from rae.analytics import views
from rae.core.corpus import CorpusView
from rae.db.models import Finding, PaperParadigm, Paradigm, Snapshot, Topic
from rae.paradigm.induce import merge_paradigms, split_paradigm
from rae.scoring.features import DEFAULT_WEIGHTS, DIMENSIONS
from rae.snapshot import build_snapshot
from rae.topics.dedup import pareto_ranks, rescore
from rae.topics.generate import GenerationConfig


def test_full_snapshot(db, demo_domain):
    snap = build_snapshot(db, demo_domain.id, paradigm_target=20)
    st = snap.stats
    assert snap.status == "done"
    assert st["paradigms"]["paradigms"] == 20 and st["paradigms"]["families"] >= 2
    assert st["graph"]["edges"] > 0 and st["topics"]["inserted"] > 50
    # every paper is assigned to exactly one leaf paradigm
    leaf_ids = select(Paradigm.id).where(Paradigm.snapshot_id == snap.id, Paradigm.level == 1)
    n_assign = len(db.scalars(select(PaperParadigm).where(PaperParadigm.paradigm_id.in_(leaf_ids))).all())
    assert n_assign == st["paradigms"]["papers_clustered"]
    # topics carry deterministic, bounded, auditable scores and real evidence
    view = CorpusView.load(db, demo_domain.id)
    for t in db.scalars(select(Topic).where(Topic.snapshot_id == snap.id).limit(200)):
        assert 0 <= t.total_score <= 1 and 0 <= t.confidence <= 1
        assert set(t.scores) == set(DIMENSIONS)
        assert abs(sum(t.scores.values()) - t.total_score) < 1e-9
        for cid, pids in t.evidence["component_papers"].items():
            assert pids and all(int(cid) in view.paper_concepts[p] for p in pids)
    kinds = {k for (k,) in db.execute(select(Topic.kind).where(Topic.snapshot_id == snap.id).distinct())}
    assert {"method_problem", "method_problem_object", "method_combination"} <= kinds
    # never-combined pairs only (max_pair_cooc=0)
    for t in db.scalars(select(Topic).where(Topic.snapshot_id == snap.id, Topic.kind == "method_problem")):
        assert t.features["cooc_all"] == 0
    # ranking: duplicates removed, ranks contiguous
    ranks = sorted(r for (r,) in db.execute(select(Topic.rank).where(Topic.snapshot_id == snap.id, Topic.rank.is_not(None))))
    assert ranks == list(range(1, len(ranks) + 1))


def test_deterministic(db, demo_domain):
    a = build_snapshot(db, demo_domain.id, paradigm_target=10)
    b = build_snapshot(db, demo_domain.id, paradigm_target=10)
    ta = [(t.signature, round(t.total_score, 9)) for t in db.scalars(select(Topic).where(Topic.snapshot_id == a.id).order_by(Topic.signature))]
    tb = [(t.signature, round(t.total_score, 9)) for t in db.scalars(select(Topic).where(Topic.snapshot_id == b.id).order_by(Topic.signature))]
    assert ta == tb


def test_merge_and_split(db, demo_domain):
    snap = build_snapshot(db, demo_domain.id, paradigm_target=8)
    view = CorpusView.load(db, demo_domain.id)
    leaves = db.scalars(select(Paradigm).where(Paradigm.snapshot_id == snap.id, Paradigm.level == 1)
                        .order_by(Paradigm.size.desc())).all()
    a, b = leaves[0], leaves[1]
    total = a.size + b.size
    merged = merge_paradigms(db, view, a.id, b.id)
    assert merged.size == total and db.get(Paradigm, b.id).status == "merged"
    kids = split_paradigm(db, view, merged.id, 2)
    assert sum(k.size for k in kids) == total and db.get(Paradigm, merged.id).status == "split"


def test_rescore_changes_ranking(db, demo_domain):
    snap = build_snapshot(db, demo_domain.id, paradigm_target=8)
    top = lambda: db.scalars(select(Topic).where(Topic.snapshot_id == snap.id, Topic.rank == 1)).one().id  # noqa: E731
    w = dict.fromkeys(DEFAULT_WEIGHTS, 0.0)
    w["low_competition"] = 1.0
    rescore(db, snap.id, w)
    t = db.get(Topic, top())
    best = max(x.features["low_competition"] for x in db.scalars(select(Topic).where(Topic.snapshot_id == snap.id, Topic.tier >= 2)))
    assert abs(t.features["low_competition"] - best) < 1e-9


def test_pareto_ranks():
    F = np.array([[1, 1], [0, 2], [0.5, 0.5], [0, 0]])
    assert pareto_ranks(F).tolist() == [1, 1, 2, 3]


def test_findings_have_evidence(db, demo_domain):
    snap = build_snapshot(db, demo_domain.id, paradigm_target=8)
    fs = db.scalars(select(Finding).where(Finding.snapshot_id == snap.id)).all()
    assert any(f.kind == "gap" for f in fs)
    for f in fs:
        assert f.evidence and f.concept_ids


def test_views(db, demo_domain):
    snap = build_snapshot(db, demo_domain.id, paradigm_target=8)
    assert len(views.field_map(db, snap.id)["nodes"]) > 10
    g = views.paradigm_graph(db, snap.id)
    assert any(e["type"] == "contains" for e in g["edges"])
    gm = views.gap_matrix(db, snap.id)
    assert len(gm["counts"]) == len(gm["rows"])
    assert views.leaderboard(db, snap.id, 5)
    tr = views.trends(db, demo_domain.id)
    assert tr["years"] and tr["rising"]


def test_large_candidate_cap(db, demo_domain):
    snap = build_snapshot(db, demo_domain.id, paradigm_target=5,
                          gen=GenerationConfig(min_support=1, max_pair_cooc=3, max_candidates=50))
    assert snap.stats["topics"]["generated"] <= 50
    assert db.get(Snapshot, snap.id).status == "done"


def test_short_corpus_momentum_and_percentile_plausibility(db, demo_domain):
    """A corpus spanning ~2 years must still have a 'recent' window (momentum used to be constant 0.5)."""
    from datetime import date

    from rae.scoring.features import FeatureContext

    v = CorpusView.load(db, demo_domain.id, start=date(2024, 1, 1))
    assert v.span_days < 800
    ctx = FeatureContext(v, 3)
    mom = np.array(list(ctx.momentum_c.values()))
    assert mom.std() > 0.01 and ctx.windows["recent_days"] < v.span_days
    pos = ctx.plaus[ctx.plaus > 0]
    assert pos.max() == 1.0 and 0.4 < float(np.median(pos)) < 0.6  # uniform spread, same order as raw
    i, j = np.unravel_index(np.argmax(ctx.plaus_raw), ctx.plaus_raw.shape)
    assert ctx.plaus[i, j] == 1.0


def test_field_wide_problem_is_not_paired():
    from types import SimpleNamespace

    from rae.topics.generate import _pairable_problems

    sup = {1: 600, 2: 140, 3: 120, 4: 100, 5: 90, 6: 50}
    ctx = SimpleNamespace(view=SimpleNamespace(papers=range(4500), support=sup), P=list(sup))
    ok = _pairable_problems(ctx, GenerationConfig())
    assert list(ok) == [False, True, True, True, True, True]
    sup2 = {1: 100, 2: 90, 3: 80, 4: 60, 5: 50}  # no outlier (demo-like): keep everything
    ctx2 = SimpleNamespace(view=SimpleNamespace(papers=range(600), support=sup2), P=list(sup2))
    assert _pairable_problems(ctx2, GenerationConfig()).all()


def test_lexical_relatives_lower_novelty():
    from types import SimpleNamespace

    from rae.scoring.features import _lexical_relatives

    names = {1: "reinforcement learning", 2: "deep reinforcement learning", 3: "model reinforcement learning",
             4: "diffusion policy", 5: "learning"}
    v = SimpleNamespace(concepts={c: ("method", k, k) for c, k in names.items()})
    rel = _lexical_relatives(v, [1, 2, 3, 4, 5])
    assert set(rel[0]) == {1, 2} and 0 in rel[1] and 3 not in rel
