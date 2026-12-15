import json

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

    from rae.topics.generate import _pairable_problems, _specific_methods

    keys = {1: "dexterous manipulation", 2: "generalization", 3: "hand manipulation", 4: "dexterous robot manipulation",
            5: "contact rich manipulation", 6: "dexterous"}
    sup = {1: 600, 2: 140, 3: 120, 4: 100, 5: 90, 6: 50}
    concepts = {c: ("problem", k, k) for c, k in keys.items()}
    concepts.update({10: ("method", "manipulation policy", ""), 11: ("method", "diffusion policy", ""),
                     12: ("method", "learning dexterous manipulation", "")})
    view = SimpleNamespace(papers=range(4500), support=sup, concepts=concepts)
    ctx = SimpleNamespace(view=view, P=list(sup), M=[10, 11, 12])
    ok = _pairable_problems(ctx, GenerationConfig())
    # the field itself, and problems made only of field words + filler, are not paired
    assert list(ok) == [False, True, True, False, True, False]
    assert list(_specific_methods(ctx, GenerationConfig())) == [False, True, False]
    sup2 = {1: 100, 2: 90, 3: 80, 4: 60, 5: 50}  # no outlier (demo-like): keep everything
    view2 = SimpleNamespace(papers=range(600), support=sup2, concepts=concepts)
    ctx2 = SimpleNamespace(view=view2, P=list(sup2))
    assert _pairable_problems(ctx2, GenerationConfig()).all()


def test_lexical_relatives_lower_novelty():
    from types import SimpleNamespace

    from rae.scoring.features import _lexical_relatives

    names = {1: "reinforcement learning", 2: "deep reinforcement learning", 3: "model reinforcement learning",
             4: "diffusion policy", 5: "learning"}
    v = SimpleNamespace(concepts={c: ("method", k, k) for c, k in names.items()})
    rel = _lexical_relatives(v, [1, 2, 3, 4, 5])
    assert set(rel[0]) == {1, 2} and 0 in rel[1] and 3 not in rel


def test_raw_text_co_mentions_count_as_done(db, demo_domain):
    """A pair that extraction never linked but whose words co-occur in a title/abstract is not 'new'."""
    from rae.ingest.service import IngestStats, upsert_paper
    from rae.scoring.features import FeatureContext
    from rae.sources.base import RawPaper

    v0 = CorpusView.load(db, demo_domain.id)
    ctx0 = FeatureContext(v0, 3)
    i, j = np.argwhere((ctx0.C_MP == 0) & (ctx0.T_MP == 0) & (ctx0.plaus > 0))[0]
    m, p = v0.name(ctx0.M[i]), v0.name(ctx0.P[j])
    upsert_paper(db, demo_domain, RawPaper("demo", "demo:mention", "[DEMO] A short note",
                                           f"In passing we remark that {m} might matter for {p}.",
                                           published_date=v0.max_date), IngestStats(), is_demo=True)
    db.commit()
    v1 = CorpusView.load(db, demo_domain.id)  # the new paper has no extracted elements at all
    ctx1 = FeatureContext(v1, 3)
    assert ctx1.C_MP[i, j] == 0 and ctx1.T_MP[i, j] >= 1
    f = ctx1.features("method_problem", [ctx0.M[i], ctx0.P[j]])
    assert f["cooc_all"] == 0 and f["cooc_text"] >= 1 and f["novelty"] < 0.6


def test_novelty_gate_blocks_crowded_neighbourhoods(db, demo_domain):
    snap = build_snapshot(db, demo_domain.id, paradigm_target=10)
    pairs = list(db.scalars(select(Topic).where(Topic.snapshot_id == snap.id, Topic.kind == "method_problem")))
    assert pairs and all(t.features["near_cooc"] <= 2 and t.features["cooc_text"] == 0 for t in pairs)
    snap2 = build_snapshot(db, demo_domain.id, paradigm_target=10, gen=GenerationConfig(max_near_cooc=None))
    n2 = len(db.scalars(select(Topic).where(Topic.snapshot_id == snap2.id, Topic.kind == "method_problem")).all())
    assert n2 >= len(pairs)


def test_diversify_limits_repeats_of_one_component():
    from types import SimpleNamespace

    from rae.topics.dedup import diversify

    def row(i, m, p):
        return SimpleNamespace(id=i, components=[{"concept_id": m, "type": "method"}, {"concept_id": p, "type": "problem"}])

    rows = [row(i, 100 + i, 1) for i in range(5)] + [row(9, 200, 2)]
    out = [r.id for r in diversify(rows, 3)]
    assert out == [0, 1, 2, 9, 3, 4]


def test_paradigm_transfer_represents_its_pair(db, demo_domain):
    snap = build_snapshot(db, demo_domain.id, paradigm_target=10)
    topics = {t.id: t for t in db.scalars(select(Topic).where(Topic.snapshot_id == snap.id, Topic.tier >= 2))}
    transfers = [t for t in topics.values() if t.kind == "paradigm_transfer"]
    assert transfers
    for t in transfers:
        if t.duplicate_of is not None:  # never hidden behind the plain pair with the same components
            assert topics[t.duplicate_of].kind != "method_problem" or (
                topics[t.duplicate_of].total_score > t.total_score)
    assert any(t.rank is not None for t in transfers)


def test_diversify_same_pair_and_promote_kinds():
    from types import SimpleNamespace

    from rae.topics.dedup import diversify, promote_kinds

    def row(i, m, p, o=None, kind="method_problem"):
        comps = [{"concept_id": m, "type": "method"}, {"concept_id": p, "type": "problem"}]
        if o:
            comps.append({"concept_id": o, "type": "object"})
        return SimpleNamespace(id=i, kind=kind, components=comps)

    rows = [row(1, 10, 20, 30, "method_problem_object"), row(2, 10, 20, 31, "method_problem_object"), row(3, 11, 21)]
    assert [r.id for r in diversify(rows, 3)] == [1, 3, 2]
    rows = [row(i, 100 + i, 200 + i) for i in range(8)] + [row(50, 300, 400, kind="paradigm_transfer")]
    out = [r.id for r in promote_kinds(rows, {"paradigm_transfer": 3})]
    assert out[2] == 50 and sorted(out) == sorted(r.id for r in rows)


def test_review_export_import_demotes_rejected(db, demo_domain, tmp_path):
    from typer.testing import CliRunner

    from rae.cli import app
    from rae.scoring.llm_review import export_for_review

    snap = build_snapshot(db, demo_domain.id, paradigm_target=8)
    recs = export_for_review(db, snap.id, top_k=5)
    assert len(recs) == 5 and all(r["components"] and "features" in r for r in recs)
    assert any(c["evidence"] for r in recs for c in r["components"])
    first = recs[0]["topic_id"]
    f = tmp_path / "rev.jsonl"
    f.write_text(json.dumps({"topic_id": first, "verdict": "weak", "coherent": False, "issues": ["vague problem"]})
                 + "\n" + json.dumps({"topic_id": recs[1]["topic_id"], "verdict": "promising", "coherent": True}) + "\n")
    db.commit()
    res = CliRunner().invoke(app, ["review-import", str(f), "--reviewer", "test"])
    assert res.exit_code == 0, res.output
    db.expire_all()
    t = db.get(Topic, first)
    assert t.llm_review["model"] == "test" and t.rank > 5
    assert db.get(Topic, recs[1]["topic_id"]).rank == 1


def test_plan_metric_filter_and_informative_baselines(db, demo_domain):
    from rae.core.corpus import CorpusView
    from rae.planning.plan import _metric_ok, deterministic_plan

    snap = build_snapshot(db, demo_domain.id, paradigm_target=8)
    view = CorpusView.load(db, demo_domain.id)
    t = db.scalars(select(Topic).where(Topic.snapshot_id == snap.id, Topic.rank == 1)).one()
    plan = deterministic_plan(db, t, view)
    m0 = plan["minimal_validation_experiment"]["primary_metric"]
    assert m0 == "task success rate" or any(_metric_ok(view, x["concept_id"]) for x in plan["metrics"]
                                            if x["name"] == m0)
    assert all("role" in b for b in plan["baselines"])


def test_diversify_rounds_and_promotion_never_repeats_a_pair():
    from types import SimpleNamespace

    from rae.topics.dedup import diversify, promote_kinds

    def row(i, m, p, o=None, kind="method_problem"):
        comps = [{"concept_id": m, "type": "method"}, {"concept_id": p, "type": "problem"}]
        if o:
            comps.append({"concept_id": o, "type": "object"})
        return SimpleNamespace(id=i, kind=kind, components=comps)

    # five topics on one problem, cap 2: round 1 takes two, round 2 two more, round 3 the last; within a
    # round the order is by score, and round-2 topics do not come back as one block
    rows = [row(i, 10 + i, 99) for i in range(5)] + [row(9, 50, 60)]
    assert [r.id for r in diversify(rows, 2)] == [0, 1, 9, 2, 3, 4]
    # a paradigm transfer carrying the pair already listed at #1 is not promoted into the head
    rows = [row(1, 10, 20, 30, "method_problem_object")] + [row(i, 100 + i, 200 + i) for i in range(2, 8)] \
        + [row(50, 10, 20, kind="paradigm_transfer"), row(51, 300, 400, kind="paradigm_transfer")]
    out = [r.id for r in promote_kinds(rows, {"paradigm_transfer": 3})]
    assert out[2] == 51 and out.index(50) > out.index(1) and sorted(out) == sorted(r.id for r in rows)
    # and a plain topic whose pair a promoted transfer already carries moves behind the head
    rows = [row(i, 100 + i, 200 + i) for i in range(4)] + [row(60, 10, 20, 30, "method_problem_object")] \
        + [row(70, 10, 20, kind="paradigm_transfer")]
    out = [r.id for r in promote_kinds(rows, {"paradigm_transfer": 2}, head_len=5)]
    assert out[1] == 70 and out[-1] == 60


def test_property_words_make_symptoms_not_problems():
    from rae.core.text import canonical_key
    from rae.extract.lexicon import BLOCKED_KEYS, is_generic

    def dropped(p):
        k = canonical_key(p)
        return k in BLOCKED_KEYS or is_generic(k.split())

    for p in ("limited generalization", "inefficient exploration", "covariate shift", "data scarcity",
              "direct control", "high-dimensional control", "balancing", "everyday", "precise grasping"):
        assert dropped(p), p
    # real problems and names that an earlier, broader word list removed
    for p in ("stable grasping", "in-hand manipulation", "sim-to-real gap", "dexterous grasp synthesis",
              "human demonstrations", "data augmentation", "precision manipulation", "pattern recognition",
              "zero-shot generalization", "data synthesis", "three-dimensional reconstruction",
              "rapid adaptation"):
        assert not dropped(p), p


def test_plan_closest_alternative_falls_back_to_substitutes(db, demo_domain):
    from rae.core.corpus import CorpusView
    from rae.planning.plan import deterministic_plan

    snap = build_snapshot(db, demo_domain.id, paradigm_target=8)
    view = CorpusView.load(db, demo_domain.id)
    # the demo corpus names one method per paper, so alternatives must come from shared problems
    t = db.scalars(select(Topic).where(Topic.snapshot_id == snap.id, Topic.rank == 1)).one()
    plan = deterministic_plan(db, t, view)
    roles = [b["role"] for b in plan["baselines"]]
    assert roles[0] == "closest alternative to the proposed method"
    assert plan["minimal_validation_experiment"]["baselines"][0] == plan["baselines"][0]["name"]


def test_review_carries_over_to_a_rebuilt_snapshot(db, demo_domain):
    from rae.scoring.llm_review import import_reviews

    old = build_snapshot(db, demo_domain.id, paradigm_target=8)
    t_old = db.scalars(select(Topic).where(Topic.snapshot_id == old.id, Topic.rank == 1)).one()
    new = build_snapshot(db, demo_domain.id, paradigm_target=8)
    res = import_reviews(db, [{"topic_id": t_old.id, "verdict": "weak", "coherent": True}], "test",
                         snapshot_id=new.id)
    assert res["carried_over"] == 1 and not res["not_carried"]
    t_new = db.scalars(select(Topic).where(Topic.snapshot_id == new.id, Topic.title == t_old.title,
                                           Topic.kind == t_old.kind)).first()
    assert t_new.llm_review["verdict"] == "weak"


def test_promising_review_claims_its_pair_slot(db, demo_domain, tmp_path):
    from rae.scoring.llm_review import import_reviews
    from rae.topics.dedup import dedup_and_rank

    snap = build_snapshot(db, demo_domain.id, paradigm_target=8)
    ranked = list(db.scalars(select(Topic).where(Topic.snapshot_id == snap.id, Topic.rank.is_not(None))
                             .order_by(Topic.rank)))
    low = ranked[-1]
    import_reviews(db, [{"topic_id": low.id, "verdict": "promising", "coherent": True}], "test")
    dedup_and_rank(db, snap.id)
    db.commit()
    db.expire_all()
    assert db.get(Topic, low.id).rank == 1


def test_plan_metrics_and_datasets_are_measurable_and_named(db, demo_domain):
    from rae.core.corpus import CorpusView
    from rae.planning.plan import _dataset_ok, _metric_ok, deterministic_plan

    snap = build_snapshot(db, demo_domain.id, paradigm_target=8)
    view = CorpusView.load(db, demo_domain.id)
    by_key = {k: cid for cid, (_, k, _) in view.concepts.items()}
    for k in ("contact", "dexterity", "diversity"):
        if k in by_key:
            assert not _metric_ok(view, by_key[k])
    for t in db.scalars(select(Topic).where(Topic.snapshot_id == snap.id, Topic.rank <= 5)):
        plan = deterministic_plan(db, t, view)
        assert all(_metric_ok(view, m["concept_id"]) for m in plan["metrics"])
        assert all(_dataset_ok(view, d["concept_id"]) for d in plan["datasets"])


def test_dedup_keeps_the_reviewed_member_of_a_group():
    from types import SimpleNamespace

    from rae.topics.dedup import _prefer_reviewed

    rows = [SimpleNamespace(id=1, llm_review=None), SimpleNamespace(id=2, llm_review={"verdict": "promising"}),
            SimpleNamespace(id=3, llm_review=None), SimpleNamespace(id=4, llm_review=None)]
    kept, dup = _prefer_reviewed(rows, [0, 3], {2: 1, 3: 1})
    assert [rows[i].id for i in kept] == [2, 4]
    assert dup == {1: 2, 3: 2}
