"""Semantic de-duplication and ranking of scored candidates."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from rae.db.models import Topic

KIND_PRIORITY = {"contradiction": 0, "missing_mechanism": 0, "transfer": 1, "paradigm_transfer": 1,
                 "method_combination": 2, "method_problem_object": 3, "method_problem": 4}


DEFAULT_PROMOTE = {"paradigm_transfer": 5}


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


def diversify(rows: list, max_per_component: int) -> list:
    """Greedy re-ordering: a topic whose method or problem already appears ``max_per_component`` times
    higher up, or whose (method, problem) pair already appears at all (the same pair on another object), is
    moved behind the others (kept, not dropped), so the head of the list is not ten variants of one idea.
    Order among the moved topics is preserved."""
    if max_per_component <= 0:
        return rows
    seen: dict[int, int] = {}
    pairs: set[frozenset] = set()
    head, tail = [], []
    for r in rows:
        cids = [c["concept_id"] for c in r.components if c.get("type") in ("method", "problem")]
        pair = frozenset(cids)
        if any(seen.get(c, 0) >= max_per_component for c in cids) or (len(cids) >= 2 and pair in pairs):
            tail.append(r)
            continue
        for c in cids:
            seen[c] = seen.get(c, 0) + 1
        pairs.add(pair)
        head.append(r)
    return head + tail


def promote_kinds(rows: list, every: dict[str, int], head_len: int = 500) -> list:
    """Give kinds that backtests show to be realised far more often a regular place near the top: with
    ``{"paradigm_transfer": 5}`` every 5th slot of the first ``head_len`` goes to the best remaining topic of
    that kind (in rank order). On the dexterous-hand backtests paradigm transfers were realised 2-4x as often
    as plain method/problem pairs (25% vs 8%, 16% vs 4%) but their scores are on the pair scale."""
    if not every:
        return rows
    queues = {k: [r for r in rows if getattr(r, "kind", None) == k] for k in every}
    taken: set[int] = set()
    out: list = []
    rest = iter(rows)
    while len(out) < min(head_len, len(rows)):
        slot = len(out) + 1
        kind = next((k for k, n in every.items() if n > 0 and slot % n == 0 and queues[k]), None)
        if kind is not None:
            r = queues[kind].pop(0)
        else:
            r = next((x for x in rest if x.id not in taken), None)
            if r is None:
                break
        if r.id in taken:
            continue
        taken.add(r.id)
        out.append(r)
    out += [r for r in rows if r.id not in taken]
    return out


def dedup_and_rank(s: Session, snapshot_id: int, top_n: int = 3000, threshold: float = 0.85,
                   pareto_n: int = 2000, max_per_component: int = 3,
                   promote: dict[str, int] | None = None) -> dict:
    s.execute(update(Topic).where(Topic.snapshot_id == snapshot_id).values(duplicate_of=None, rank=None, pareto_rank=None))
    rows = s.execute(
        select(Topic.id, Topic.title, Topic.components, Topic.features, Topic.total_score, Topic.kind,
               Topic.llm_review)
        .where(Topic.snapshot_id == snapshot_id, Topic.tier >= 2)
        .order_by(Topic.total_score.desc()).limit(top_n)
    ).all()
    # On equal scores the richer framing represents a group with the same components: a paradigm transfer
    # says the same (method, problem) pair plus which paradigm it carries over, so it is kept and the plain
    # pair is marked as its duplicate.
    rows = sorted(rows, key=lambda r: (-round(r.total_score or 0.0, 9), KIND_PRIORITY.get(r.kind, 9)))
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
    from rae.scoring.llm_review import is_rejected

    kept = [rows[i] for i in kept]
    rejected = [r for r in kept if is_rejected(r.llm_review)]  # reviewed as weak / incoherent: kept, ranked last
    kept_rows = diversify([r for r in kept if not is_rejected(r.llm_review)], max_per_component)
    kept_rows = promote_kinds(kept_rows, DEFAULT_PROMOTE if promote is None else promote) + rejected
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
