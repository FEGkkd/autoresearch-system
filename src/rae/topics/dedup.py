"""Semantic de-duplication and ranking of scored candidates."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from rae.db.models import Topic


def pareto_ranks(F: np.ndarray) -> np.ndarray:
    """Non-dominated sorting (maximisation). Returns 1-based front index per row."""
    n = F.shape[0]
    ranks = np.zeros(n, dtype=int)
    remaining = np.arange(n)
    front = 1
    while remaining.size:
        sub = F[remaining]
        ge = (sub[:, None, :] >= sub[None, :, :]).all(-1)
        gt = (sub[:, None, :] > sub[None, :, :]).any(-1)
        dominated = (ge & gt).any(0)
        nd = remaining[~dominated]
        ranks[nd] = front
        remaining = remaining[dominated]
        front += 1
    return ranks


def dedup_and_rank(s: Session, snapshot_id: int, top_n: int = 3000, threshold: float = 0.85,
                   pareto_n: int = 2000) -> dict:
    s.execute(update(Topic).where(Topic.snapshot_id == snapshot_id).values(duplicate_of=None, rank=None, pareto_rank=None))
    rows = s.execute(
        select(Topic.id, Topic.title, Topic.components, Topic.features, Topic.total_score)
        .where(Topic.snapshot_id == snapshot_id, Topic.tier >= 2)
        .order_by(Topic.total_score.desc()).limit(top_n)
    ).all()
    if not rows:
        return {"duplicates": 0, "ranked": 0}
    texts = [" ".join(c["name"] for c in r.components) + " | " + r.title for r in rows]
    X = normalize(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts))
    sims = (X @ X.T).toarray()
    dup_of: dict[int, int] = {}
    kept: list[int] = []
    by_components: dict[frozenset, int] = {}
    for i in range(len(rows)):
        comp_key = frozenset(c["concept_id"] for c in rows[i].components)
        hit = by_components.get(comp_key)
        if hit is None:
            hit = next((k for k in kept if sims[i, k] >= threshold), None)
        if hit is not None:
            dup_of[rows[i].id] = rows[hit].id
        else:
            kept.append(i)
            by_components[comp_key] = i
    for tid, d in dup_of.items():
        s.execute(update(Topic).where(Topic.id == tid).values(duplicate_of=d))
    from rae.scoring.features import DIMENSIONS

    kept_rows = [rows[i] for i in kept]
    for r, row in enumerate(kept_rows, start=1):
        s.execute(update(Topic).where(Topic.id == row.id).values(rank=r))
    P = kept_rows[:pareto_n]
    if P:
        F = np.array([[r.features.get(d, 0.0) for d in DIMENSIONS] for r in P])
        pr = pareto_ranks(F)
        for row, k in zip(P, pr, strict=True):
            s.execute(update(Topic).where(Topic.id == row.id).values(pareto_rank=int(k)))
    s.flush()
    return {"duplicates": len(dup_of), "ranked": len(kept_rows)}


def rescore(s: Session, snapshot_id: int, weights: dict[str, float]) -> int:
    """Re-weight existing candidates without regenerating them (weights are user-adjustable)."""
    from rae.scoring.features import score

    n = 0
    for t in s.scalars(select(Topic).where(Topic.snapshot_id == snapshot_id, Topic.tier >= 2)):
        t.total_score, t.scores = score(t.features, weights)
        n += 1
    s.flush()
    dedup_and_rank(s, snapshot_id)
    return n
