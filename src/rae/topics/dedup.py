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


def _pair(r) -> frozenset:
    return frozenset(c["concept_id"] for c in r.components if c.get("type") in ("method", "problem"))


def diversify(rows: list, max_per_component: int) -> list:
    """Greedy re-ordering in rounds: within a round, a topic whose method or problem already appears
    ``max_per_component`` times, or whose (method, problem) pair already appears at all (the same pair on
    another object), is deferred to the next round (kept, not dropped). So the head is not ten variants of one
    idea, and the topics deferred from round 1 come back spread out again rather than as one block of
    "stable grasping" variants in score order."""
    if max_per_component <= 0:
        return rows
    out: list = []
    pending = rows
    while pending:
        seen: dict[int, int] = {}
        pairs: set[frozenset] = set()
        tail = []
        for r in pending:
            pair = _pair(r)
            if any(seen.get(c, 0) >= max_per_component for c in pair) or (len(pair) >= 2 and pair in pairs):
                tail.append(r)
                continue
            for c in pair:
                seen[c] = seen.get(c, 0) + 1
            pairs.add(pair)
            out.append(r)
        pending = tail
    return out


def promote_kinds(rows: list, every: dict[str, int], head_len: int = 500) -> list:
    """Give kinds that backtests show to be realised far more often a regular place near the top: with
    ``{"paradigm_transfer": 5}`` every 5th slot of the first ``head_len`` goes to the best remaining topic of
    that kind (in rank order). On the dexterous-hand backtests paradigm transfers were realised 2-4x as often
    as plain method/problem pairs (25% vs 8%, 16% vs 4%) but their scores are on the pair scale."""
    if not every:
        return rows
    queues = {k: [r for r in rows if getattr(r, "kind", None) == k] for k in every}
    taken: set[int] = set()
    pairs: set[frozenset] = set()  # a promoted topic must not repeat a (method, problem) pair already listed
    promoted: set[frozenset] = set()
    out: list = []
    rest = iter(rows)
    while len(out) < min(head_len, len(rows)):
        slot = len(out) + 1
        kind = next((k for k, n in every.items() if n > 0 and slot % n == 0 and queues[k]), None)
        if kind is not None:
            r = queues[kind].pop(0)
            if r.id in taken or _pair(r) in pairs:
                continue
            promoted.add(_pair(r))
        else:
            # a topic whose pair a promoted topic already carries moves behind the head
            r = next((x for x in rest if x.id not in taken and _pair(x) not in promoted), None)
            if r is None:
                break
        taken.add(r.id)
        pairs.add(_pair(r))
        out.append(r)
    out += [r for r in rows if r.id not in taken]
    return out


def _prefer_reviewed(rows: list, kept: list[int], dup_of: dict[int, int]) -> tuple[list[int], dict[int, int]]:
    """A duplicate group is represented by a member a reviewer has judged, if the score-first keeper has no
    review: otherwise a review given on one framing (a plain pair) is lost when a new, unreviewed framing of the
    same components (a paradigm transfer) appears after a rebuild."""
    pos = {r.id: i for i, r in enumerate(rows)}
    groups: dict[int, list[int]] = {}
    for tid, d in dup_of.items():
        groups.setdefault(d, []).append(tid)
    swap: dict[int, int] = {}
    for keeper_id, members in groups.items():
        if rows[pos[keeper_id]].llm_review:
            continue
        reviewed = [m for m in members if rows[pos[m]].llm_review]
        if reviewed:
            swap[keeper_id] = min(reviewed, key=lambda m: pos[m])
    if not swap:
        return kept, dup_of
    new_dup: dict[int, int] = {}
    for tid, d in dup_of.items():
        new_keeper = swap.get(d, d)
        if tid != new_keeper:
            new_dup[tid] = new_keeper
    for old_keeper, new_keeper in swap.items():
        new_dup[old_keeper] = new_keeper
    kept = sorted({swap.get(rows[i].id, rows[i].id) for i in kept}, key=lambda t: pos[t])
    return [pos[t] for t in kept], new_dup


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
    kept, dup_of = _prefer_reviewed(rows, kept, dup_of)
    for tid, d in dup_of.items():
        s.execute(update(Topic).where(Topic.id == tid).values(duplicate_of=d))
    from rae.scoring.features import DIMENSIONS
    from rae.scoring.llm_review import is_rejected

    kept = [rows[i] for i in kept]
    rejected = [r for r in kept if is_rejected(r.llm_review)]  # reviewed as weak / incoherent: kept, ranked last
    # topics a reviewer judged promising claim their component and pair slots first (in score order), so a
    # weaker topic on the same (method, problem) pair cannot push them into the overflow
    promising = [r for r in kept if (r.llm_review or {}).get("verdict") == "promising" and not is_rejected(r.llm_review)]
    pids = {r.id for r in promising}
    others = [r for r in kept if r.id not in pids and not is_rejected(r.llm_review)]
    kept_rows = diversify(promising + others, max_per_component)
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
