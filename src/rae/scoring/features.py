"""Deterministic, evidence-backed features for candidate topics.

Every feature value is derived from counts in the (time-sliced) corpus and is stored next to the raw
counts it came from, so each score can be audited."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rae.core.corpus import CorpusView

DIMENSIONS = ("novelty", "plausibility", "momentum", "feasibility", "impact", "low_competition")
DEFAULT_WEIGHTS = {
    "novelty": 0.25, "plausibility": 0.20, "momentum": 0.15,
    "feasibility": 0.15, "impact": 0.15, "low_competition": 0.10,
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
        mx = float(pred.max()) if pred.size else 0.0
        self.plaus = pred / mx if mx > 0 else pred
        # momentum: growth of a concept in the recent window vs. its earlier rate
        recent = v.recent_papers(RECENT_DAYS)
        years_span = max(1.0, len(v.years))
        self.recent_count = {c: len(v.concept_papers.get(c, set()) & recent) for c in v.concepts}
        recent_share_expected = min(1.0, (RECENT_DAYS / 365) / years_span)
        self.momentum_c: dict[int, float] = {}
        for c in v.concepts:
            tot = v.support[c]
            exp_recent = tot * recent_share_expected
            growth = (self.recent_count[c] + 1) / (exp_recent + 1)
            self.momentum_c[c] = float(1 / (1 + np.exp(-2 * np.log(growth))))
        comp_recent = v.recent_papers(COMPETITION_DAYS)
        self.C_MP_recent = self._restricted_incidence(comp_recent)
        self.max_sup_P = max([v.support[c] for c in self.P], default=1)
        self.max_sup_O = max([v.support[c] for c in self.O], default=1)
        self.ndata_P = (self.C_PD > 0).sum(axis=1) if self.C_PD.size else np.zeros(len(self.P))
        self.coverage = v.extraction_coverage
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
        # novelty: nobody (or almost nobody) has combined all components yet
        f["novelty"] = float(np.exp(-cooc_all / 1.5))
        if kind in ("contradiction", "missing_mechanism"):
            f["novelty"] = float(_sat(extra_evidence, 3))  # the open question itself is the novelty
        # plausibility: structural evidence that the components belong together
        pl = []
        for m in methods:
            for p in problems:
                pl.append(self.plaus[self.mi[m], self.pi[p]])
        if len(methods) >= 2:
            pl.append(self.S_M[self.mi[methods[0]], self.mi[methods[1]]])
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
                comp_raw += float(self.C_MP_recent[i, j] + self.C_MP_recent[i, sim].sum())
        f["recent_competitors"] = comp_raw
        f["low_competition"] = float(np.exp(-comp_raw / 4))
        # confidence is independent of the score: how much evidence backs the features
        f["confidence"] = float(_sat(min(sup) if sup else 0, 6) * min(1.0, self.coverage / 0.8)
                                * (0.5 + 0.5 * self.mean_conf))
        return f


def score(features: dict[str, float], weights: dict[str, float]) -> tuple[float, dict[str, float]]:
    tot_w = sum(max(0.0, w) for w in weights.values()) or 1.0
    parts = {d: weights.get(d, 0.0) / tot_w * float(features.get(d, 0.0)) for d in DIMENSIONS}
    return float(sum(parts.values())), parts
