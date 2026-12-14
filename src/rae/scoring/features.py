"""Deterministic, evidence-backed features for candidate topics.

Every feature value is derived from counts in the (time-sliced) corpus and is stored next to the raw
counts it came from, so each score can be audited."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rae.core.corpus import CorpusView
from rae.extract.lexicon import GENERIC

DIMENSIONS = ("novelty", "plausibility", "momentum", "feasibility", "impact", "low_competition")
# Novelty is enforced as a gate at generation time (never combined, not even under a broader/narrower name;
# see GenerationConfig.max_near_cooc). Among the open candidates, the ranking favours "ripeness": the two
# dimensions that predicted realisation in time-sliced backtests on a real corpus (plausibility,
# feasibility) carry most of the weight. Weight profiles can override this.
DEFAULT_WEIGHTS = {
    "novelty": 0.10, "plausibility": 0.30, "momentum": 0.10,
    "feasibility": 0.30, "impact": 0.10, "low_competition": 0.10,
}
RECENT_DAYS = 730
COMPETITION_DAYS = 365


def _sat(x: float | np.ndarray, scale: float) -> float | np.ndarray:
    return 1.0 - np.exp(-np.asarray(x, dtype=float) / scale)


@dataclass
class FeatureContext:
    view: CorpusView
    min_support: int = 3

    def __post_init__(self) -> None:
        v = self.view
        ms = self.min_support
        self.M = v.concepts_of_type("method", ms)
        self.P = v.concepts_of_type("problem", ms)
        self.O = v.concepts_of_type("object", ms)
        self.D = v.concepts_of_type("dataset", max(1, ms - 1))
        self.V = v.concepts_of_type("variable", ms)
        self.mi = {c: i for i, c in enumerate(self.M)}
        self.pi = {c: i for i, c in enumerate(self.P)}
        self.C_MP = v.incidence(self.M, self.P) if self.M and self.P else np.zeros((len(self.M), len(self.P)))
        self.C_PD = v.incidence(self.P, self.D) if self.P and self.D else np.zeros((len(self.P), 0))
        # second-order link prediction between methods and problems
        C = self.C_MP
        Pn = C / np.maximum(1e-9, np.linalg.norm(C, axis=0, keepdims=True))
        Mn = C / np.maximum(1e-9, np.linalg.norm(C, axis=1, keepdims=True))
        self.S_M = Mn @ Mn.T if C.size else np.zeros((len(self.M), len(self.M)))
        self.S_P = Pn.T @ Pn if C.size else np.zeros((len(self.P), len(self.P)))
        np.fill_diagonal(self.S_M, 0)
        np.fill_diagonal(self.S_P, 0)
        # degree-normalised so that popular problems/methods do not dominate the prediction
        Cn = C / np.sqrt(np.maximum(1e-9, C.sum(1, keepdims=True)) * np.maximum(1e-9, C.sum(0, keepdims=True)))
        pred = (self.S_M @ Cn + Cn @ self.S_P) if C.size else C
        # Raw link-prediction scores are heavy-tailed (a few hub pairs near 1, the rest near 0), which made
        # plausibility almost invisible next to the other dimensions. Use the percentile among all positive
        # method-problem cells instead (same order, uniform spread). ``plaus_raw`` keeps the raw value.
        self.plaus_raw = pred
        self.plaus = _percentile(pred)
        self.S_M_pct = _percentile(self.S_M)
        # momentum: growth of a concept in the recent window vs. the corpus as a whole. Windows scale with
        # the corpus' time span, so a two-year corpus still has a "recent" part to compare against.
        span = v.span_days
        recent_days = int(min(RECENT_DAYS, max(60, span / 3)))
        recent = v.recent_papers(recent_days)
        dated = sum(1 for p in v.papers.values() if p.published_date)
        share = len(recent) / dated if dated else 0.0
        self.windows = {"span_days": span, "recent_days": recent_days, "recent_share": share}
        self.recent_count = {c: len(v.concept_papers.get(c, set()) & recent) for c in v.concepts}
        self.momentum_c: dict[int, float] = {}
        for c in v.concepts:
            growth = (self.recent_count[c] + 1) / (v.support[c] * share + 1)
            self.momentum_c[c] = float(1 / (1 + np.exp(-2 * np.log(growth))))
        comp_days = int(min(COMPETITION_DAYS, max(60, span / 3)))
        self.windows["competition_days"] = comp_days
        comp_recent = v.recent_papers(comp_days)
        self.C_MP_recent = self._restricted_incidence(comp_recent)
        # raw-text co-mentions (title + abstract): the honest answer to "has anyone combined them yet?"
        if self.M and self.P:
            TM, TP = v.mention_matrix(self.M), v.mention_matrix(self.P)
            self.T_MP = np.asarray((TM @ TP.T).todense())
            cols = np.zeros(len(v._pid_index), dtype=np.float32)
            for pid in comp_recent:
                cols[v._pid_index[pid]] = 1.0
            self.T_MP_recent = np.asarray((TM.multiply(cols[None, :]) @ TP.T).todense())
        else:
            self.T_MP = np.zeros((len(self.M), len(self.P)))
            self.T_MP_recent = self.T_MP
        self.max_sup_P = max([v.support[c] for c in self.P], default=1)
        self.max_sup_O = max([v.support[c] for c in self.O], default=1)
        self.ndata_P = (self.C_PD > 0).sum(axis=1) if self.C_PD.size else np.zeros(len(self.P))
        self.coverage = v.extraction_coverage
        self.rel_M = _lexical_relatives(v, self.M)
        self.rel_P = _lexical_relatives(v, self.P)
        # NEAR[i, j]: most papers that already combine a broader/narrower variant of method i with problem j
        # (or method i with a variant of problem j), counting both extracted and raw-text co-mentions
        D = np.maximum(self.C_MP, self.T_MP)
        near = np.zeros_like(D)
        for i, rel in self.rel_M.items():
            near[i] = np.maximum(near[i], D[rel].max(axis=0))
        for j, rel in self.rel_P.items():
            near[:, j] = np.maximum(near[:, j], D[:, rel].max(axis=1))
        self.NEAR = near
        confs = [e.confidence for e in v.elements if e.concept_id is not None]
        self.mean_conf = float(np.mean(confs)) if confs else 0.0

    def _restricted_incidence(self, paper_ids: set[int]) -> np.ndarray:
        v = self.view
        if not self.M or not self.P:
            return np.zeros((len(self.M), len(self.P)))
        idx = v._pid_index
        cols = np.zeros(len(idx), dtype=np.float32)
        for pid in paper_ids:
            cols[idx[pid]] = 1.0
        A = v.incidence_matrix(self.M).multiply(cols[None, :])
        B = v.incidence_matrix(self.P)
        return np.asarray((A @ B.T).todense())

    # ------------------------------------------------------------------ per-candidate
    def features(self, kind: str, comps: list[int], extra_evidence: int = 0) -> dict[str, float]:
        v = self.view
        methods = [c for c in comps if c in self.mi]
        problems = [c for c in comps if c in self.pi]
        objects = [c for c in comps if v.type_of(c) == "object"]
        cooc_all = len(v.cooc(*comps)) if comps else 0
        sup = [v.support[c] for c in comps]
        f: dict[str, float] = {"cooc_all": cooc_all, "min_support": min(sup) if sup else 0}
        # papers whose title/abstract mention every component (extraction misses many of them)
        f["cooc_text"] = float(len(set.intersection(*v.mention_papers(comps).values()))) if comps else 0.0
        # novelty: nobody (or almost nobody) has combined all components yet -- not even under a broader or
        # narrower name ("model-based RL" is not new for a problem that "reinforcement learning" is used on)
        near = 0.0
        for m in methods:
            for p in problems:
                near = max(near, self.near_cooc(m, p))
        f["near_cooc"] = near
        done = max(cooc_all, f["cooc_text"])
        f["novelty"] = float(np.exp(-done / 1.5) * np.exp(-near / 4))
        if kind in ("contradiction", "missing_mechanism"):
            f["novelty"] = float(_sat(extra_evidence, 3))  # the open question itself is the novelty
        # plausibility: structural evidence that the components belong together
        pl = []
        raw = []
        for m in methods:
            for p in problems:
                pl.append(self.plaus[self.mi[m], self.pi[p]])
                raw.append(self.plaus_raw[self.mi[m], self.pi[p]])
        if len(methods) >= 2:
            pl.append(self.S_M_pct[self.mi[methods[0]], self.mi[methods[1]]])
        f["plausibility_raw"] = float(np.mean(raw)) if raw else 0.0
        if kind in ("contradiction", "missing_mechanism"):
            pl.append(float(_sat(extra_evidence, 2)))
        f["plausibility"] = float(np.mean(pl)) if pl else 0.0
        f["momentum"] = float(np.mean([self.momentum_c.get(c, 0.5) for c in comps])) if comps else 0.5
        # feasibility: datasets/benchmarks exist for the problem + the method is mature enough to reuse
        nd = [int(self.ndata_P[self.pi[p]]) for p in problems] if len(self.ndata_P) else []
        f["n_datasets"] = float(np.mean(nd)) if nd else 0.0
        maturity = float(np.mean([_sat(v.support[m], 5) for m in methods])) if methods else 0.5
        f["feasibility"] = float(0.5 * _sat(f["n_datasets"], 2) + 0.5 * maturity)
        # impact: size of the community that cares about the problem / object (log-scaled)
        imp = [np.log1p(v.support[p]) / np.log1p(self.max_sup_P) for p in problems]
        imp += [np.log1p(v.support[o]) / np.log1p(self.max_sup_O) for o in objects]
        f["impact"] = float(np.mean(imp)) if imp else 0.3
        # competition: recent papers combining the method with this or very similar problems
        comp_raw = 0.0
        for m in methods:
            for p in problems:
                i, j = self.mi[m], self.pi[p]
                sim = self.S_P[j] >= 0.5
                comp_raw += float(max(self.C_MP_recent[i, j], self.T_MP_recent[i, j])
                                  + self.C_MP_recent[i, sim].sum())
        f["recent_competitors"] = comp_raw
        f["low_competition"] = float(np.exp(-comp_raw / 4))
        # confidence is independent of the score: how much evidence backs the features
        f["confidence"] = float(_sat(min(sup) if sup else 0, 6) * min(1.0, self.coverage / 0.8)
                                * (0.5 + 0.5 * self.mean_conf))
        return f


    def near_cooc(self, m: int, p: int) -> float:
        """Max co-occurrence of a lexical relative of ``m`` with ``p`` (or of ``m`` with a relative of ``p``)."""
        return float(self.NEAR[self.mi[m], self.pi[p]])


def _percentile(X: np.ndarray) -> np.ndarray:
    """Percentile rank (0, 1] of every positive entry; zeros stay 0."""
    out = np.zeros_like(X, dtype=float)
    pos = X > 0
    n = int(pos.sum())
    if n:
        from scipy.stats import rankdata

        out[pos] = rankdata(X[pos], method="average") / n
    return out


def _lexical_relatives(v: CorpusView, ids: list[int]) -> dict[int, list[int]]:
    """Index pairs (by position in ``ids``) whose keys nest: "reinforcement learning" is a relative of
    "deep reinforcement learning" and vice versa. Single generic words are never relatives."""
    toks = [frozenset(v.concepts[c][1].split()) for c in ids]
    by_tok: dict[str, list[int]] = {}
    for i, t in enumerate(toks):
        for w in t:
            by_tok.setdefault(w, []).append(i)
    rel: dict[int, list[int]] = {}
    for i, t in enumerate(toks):
        if not t:
            continue
        rarest = min(t, key=lambda w: len(by_tok[w]))
        cands = set(by_tok[rarest])
        for w in t:  # supersets of t contain every word of t
            if len(by_tok[w]) < 2000:
                cands &= set(by_tok[w])
        for k in cands:
            if k != i and t < toks[k] and (len(t) > 1 or (len(by_tok[next(iter(t))]) < 50
                                                         and next(iter(t)) not in GENERIC)):
                rel.setdefault(i, []).append(k)
                rel.setdefault(k, []).append(i)
    return rel


def score(features: dict[str, float], weights: dict[str, float]) -> tuple[float, dict[str, float]]:
    tot_w = sum(max(0.0, w) for w in weights.values()) or 1.0
    parts = {d: weights.get(d, 0.0) / tot_w * float(features.get(d, 0.0)) for d in DIMENSIONS}
    return float(sum(parts.values())), parts
