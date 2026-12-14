"""Time-slice backtesting.

Protocol: build a snapshot using ONLY papers published before ``cutoff`` (the CorpusView enforces this
and hides present-day citation counts), rank candidates, then look at papers published in
[cutoff, cutoff + horizon) to see which candidate topics were actually realised. Compare the ranking with
random, popularity and novelty-only baselines."""

from __future__ import annotations

import logging
from datetime import date, timedelta

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from rae.backtest.metrics import auc, ndcg_at_k, precision_at_k, stratified_auc
from rae.core.corpus import CorpusView
from rae.core.text import canonical_key
from rae.db.models import BacktestRun, Topic, WeightProfile
from rae.scoring.features import DIMENSIONS
from rae.snapshot import build_snapshot
from rae.topics.generate import GenerationConfig

log = logging.getLogger(__name__)


def realised(topic: Topic, future: CorpusView) -> list[int]:
    """Future papers that combine all components: extracted together, or mentioned together in the title /
    abstract (the same raw-text test that decides at the cutoff whether a pair is still open)."""
    cids = [c["concept_id"] for c in topic.components]
    if topic.kind == "missing_mechanism":
        theory = set(future.concepts_of_type("theory"))
        return sorted(p for p in future.cooc(*cids) if future.paper_concepts.get(p, set()) & theory)
    extra = {c["concept_id"]: {canonical_key(c["name"])} for c in topic.components}
    mentioned = future.mention_papers(cids, extra)
    return sorted(future.cooc(*cids) | set.intersection(*mentioned.values()))


def evaluate(s: Session, snapshot_id: int, future: CorpusView, ks: tuple[int, ...]) -> dict:
    topics = list(s.scalars(select(Topic).where(Topic.snapshot_id == snapshot_id, Topic.tier >= 2,
                                                Topic.duplicate_of.is_(None))))
    if not topics:
        return {"n_candidates": 0}
    # one pass over the future texts for every component (surface forms: future elements + the name used
    # at the cutoff), instead of one pass per topic
    extra: dict[int, set[str]] = {}
    for t in topics:
        for c in t.components:
            extra.setdefault(c["concept_id"], set()).add(canonical_key(c["name"]))
    future.mention_papers(list(extra), extra)
    y = np.zeros(len(topics))
    for i, t in enumerate(topics):
        hits = realised(t, future)
        y[i] = 1.0 if hits else 0.0
        t.evidence = {**(t.evidence or {}), "backtest_outcome": {"realised": bool(hits), "future_papers": hits[:10]}}
    score = np.array([t.total_score or 0.0 for t in topics])
    pop = np.array([float(np.prod([max(1, c["support"]) for c in t.components])) for t in topics])
    nov = np.array([t.features.get("novelty", 0.0) for t in topics])
    rng = np.random.default_rng(0)
    rand = rng.random(len(topics))
    base = float(y.mean())
    res: dict = {"n_candidates": len(topics), "n_realised": int(y.sum()), "base_rate": base,
                 "auc": {"model": auc(score, y), "popularity": auc(pop, y), "novelty_only": auc(nov, y)},
                 "feature_auc": {d: auc(np.array([t.features.get(d, 0.0) for t in topics]), y) for d in DIMENSIONS}}
    # Does the ranking carry information beyond plain popularity? AUC inside popularity deciles.
    res["auc_within_popularity_deciles"] = {
        "model": stratified_auc(score, y, np.log1p(pop)),
        **{d: stratified_auc(np.array([t.features.get(d, 0.0) for t in topics]), y, np.log1p(pop)) for d in DIMENSIONS},
    }
    tie = np.random.default_rng(1).random(len(topics))
    for name, sc in (("model", score), ("popularity", pop), ("novelty_only", nov), ("random", rand)):
        # ties are broken at random: a stable sort would silently fall back to the generation order,
        # which is itself a (plausibility) ranking and made constant baselines look strong
        order = np.lexsort((tie, -sc))
        res[name] = {f"p@{k}": precision_at_k(order, y, k) for k in ks}
        res[name].update({f"ndcg@{k}": ndcg_at_k(order, y, k) for k in ks})
    for k in ks:
        res.setdefault("lift_vs_random", {})[f"@{k}"] = (res["model"][f"p@{k}"] / base) if base > 0 else None
    by_kind: dict[str, list[float]] = {}
    for t, yy in zip(topics, y, strict=True):
        by_kind.setdefault(t.kind, []).append(yy)
    res["realised_rate_by_kind"] = {k: float(np.mean(v)) for k, v in by_kind.items()}
    s.flush()
    return res


def run_backtest(s: Session, domain_id: int, cutoff: date, horizon_days: int = 730,
                 gen: GenerationConfig | None = None, ks: tuple[int, ...] = (10, 25, 50, 100),
                 weight_profile: str | None = None, paradigm_target: int = 40,
                 include_demo: bool = True) -> BacktestRun:
    run = BacktestRun(domain_id=domain_id, cutoff_date=cutoff, horizon_days=horizon_days, status="running",
                      params={"ks": list(ks), "weight_profile": weight_profile, "llm_used": False})
    s.add(run)
    s.commit()
    snap = build_snapshot(s, domain_id, cutoff=cutoff, kind="backtest", gen=gen, weight_profile=weight_profile,
                          paradigm_target=paradigm_target, include_demo=include_demo)
    run.snapshot_id = snap.id
    future = CorpusView.load(s, domain_id, start=cutoff, cutoff=cutoff + timedelta(days=horizon_days),
                             include_demo=include_demo)
    metrics = evaluate(s, snap.id, future, ks)
    train_max = snap.stats.get("max_date")
    metrics["leakage_checks"] = {
        "train_max_date": train_max,
        "train_strictly_before_cutoff": train_max is None or train_max < cutoff.isoformat(),
        "citation_counts_hidden": True,
        "llm_used": False,
        "future_window": [cutoff.isoformat(), (cutoff + timedelta(days=horizon_days)).isoformat()],
        "future_papers": len(future.papers),
    }
    if not metrics["leakage_checks"]["train_strictly_before_cutoff"]:
        run.status = "failed"
        metrics["error"] = "leakage detected"
    else:
        run.status = "done"
    run.metrics = metrics
    s.commit()
    return run


def rolling_backtest(s: Session, domain_id: int, cutoffs: list[date], horizon_days: int = 730, **kw) -> dict:
    runs = [run_backtest(s, domain_id, c, horizon_days, **kw) for c in cutoffs]
    agg: dict = {"runs": [r.id for r in runs]}
    for key in ("p@10", "p@25", "p@50"):
        vals = [r.metrics.get("model", {}).get(key) for r in runs if r.metrics.get("model")]
        base = [r.metrics.get("base_rate") for r in runs if r.metrics.get("model")]
        if vals:
            agg[f"mean_{key}"] = float(np.mean(vals))
            agg["mean_base_rate"] = float(np.mean(base))
    return agg


def calibrate_from_backtests(s: Session, run_ids: list[int], name: str | None = None) -> WeightProfile:
    """Fit a logistic model realised ~ features over backtest candidates; non-negative, normalised
    coefficients become a new weight profile."""
    from sklearn.linear_model import LogisticRegression

    X, Y = [], []
    for rid in run_ids:
        run = s.get(BacktestRun, rid)
        if run is None or run.snapshot_id is None:
            continue
        for t in s.scalars(select(Topic).where(Topic.snapshot_id == run.snapshot_id, Topic.tier >= 2,
                                               Topic.duplicate_of.is_(None))):
            bo = (t.evidence or {}).get("backtest_outcome")
            if bo is None:
                continue
            X.append([t.features.get(d, 0.0) for d in DIMENSIONS])
            Y.append(1 if bo["realised"] else 0)
    if len(set(Y)) < 2:
        raise ValueError("need both realised and unrealised candidates to calibrate")
    clf = LogisticRegression(max_iter=1000).fit(np.array(X), np.array(Y))
    coef = np.clip(clf.coef_[0], 0, None)
    if coef.sum() == 0:
        coef = np.ones_like(coef)
    w = {d: float(c / coef.sum()) for d, c in zip(DIMENSIONS, coef, strict=True)}
    wp = WeightProfile(name=name or f"calibrated_backtest_{'_'.join(map(str, run_ids))}", weights=w,
                       source="calibrated_backtest",
                       notes=f"logistic fit on {len(Y)} candidates ({sum(Y)} realised); raw coef "
                             f"{dict(zip(DIMENSIONS, map(float, clf.coef_[0]), strict=True))}")
    s.add(wp)
    s.commit()
    return wp
