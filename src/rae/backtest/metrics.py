from __future__ import annotations

import numpy as np


def precision_at_k(order: np.ndarray, y: np.ndarray, k: int) -> float:
    k = min(k, len(order))
    return float(y[order[:k]].mean()) if k else 0.0


def ndcg_at_k(order: np.ndarray, y: np.ndarray, k: int) -> float:
    k = min(k, len(order))
    if k == 0:
        return 0.0
    disc = 1 / np.log2(np.arange(2, k + 2))
    dcg = float((y[order[:k]] * disc).sum())
    ideal = float((np.sort(y)[::-1][:k] * disc).sum())
    return dcg / ideal if ideal > 0 else 0.0


def auc(scores: np.ndarray, y: np.ndarray) -> float | None:
    """Mann-Whitney AUC; None when only one class is present."""
    pos, neg = scores[y == 1], scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]), kind="mergesort"), kind="mergesort") + 1
    # average ties
    allv = np.concatenate([pos, neg])
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1:
            ranks = ranks.astype(float)
            ranks[m] = ranks[m].mean()
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def stratified_auc(scores: np.ndarray, y: np.ndarray, strata: np.ndarray, n_bins: int = 10) -> float | None:
    """AUC computed inside quantile bins of ``strata`` (e.g. popularity) and averaged, weighted by the number of
    positive-negative pairs per bin. Answers: does the score predict *beyond* the stratifying variable?"""
    if len(scores) == 0:
        return None
    edges = np.unique(np.quantile(strata, np.linspace(0, 1, n_bins + 1)))
    bins = np.clip(np.searchsorted(edges, strata, side="right") - 1, 0, max(0, len(edges) - 2))
    num = den = 0.0
    for b in np.unique(bins):
        m = bins == b
        a = auc(scores[m], y[m])
        if a is None:
            continue
        w = float(y[m].sum() * (m.sum() - y[m].sum()))
        num += a * w
        den += w
    return num / den if den else None
