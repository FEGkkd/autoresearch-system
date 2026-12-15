"""Candidate topic generation: constrained exhaustive enumeration + heuristic (beam) expansion.

Deterministic. Candidates are built only from concepts observed in the (time-sliced) corpus, and every
candidate records the papers that support each component."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date
from itertools import combinations

import numpy as np
from sqlalchemy import delete, insert, select
from sqlalchemy.orm import Session

from rae.core.corpus import CorpusView
from rae.core.text import simhash
from rae.db.models import Finding, PaperParadigm, Paradigm, Topic
from rae.scoring.features import DEFAULT_WEIGHTS, FeatureContext, score

log = logging.getLogger(__name__)


@dataclass
class GenerationConfig:
    min_support: int = 3
    max_pair_cooc: int = 0  # 0 = only never-combined pairs; 1 = also "under-explored"
    # novelty gate: at most this many papers may combine a broader/narrower variant of the pair
    # ("flow matching" x "contact-rich manipulation" blocks "flow matching" x "contact-rich dexterous
    # manipulation"). None disables the gate.
    max_near_cooc: int | None = 2
    max_candidates: int = 200_000
    triple_beam: int = 2000  # how many top pairs to extend with objects
    objects_per_pair: int = 5
    max_object_share: float = 0.04  # objects in more than 4% of papers ("dexterous hands") add nothing
    methods_per_problem: int = 12  # for method-combination candidates
    per_paradigm: int = 25
    # a paradigm is only transferred to problems whose papers already sit partly in the paradigm's family
    # (>= this share): "dexterous-manipulation policies -> humanoid locomotion" is a different field
    min_transfer_context: float = 0.2
    # A problem that is mentioned by more than this share of the corpus AND by far more papers than the
    # next problems (``field_problem_ratio`` x the 5th largest) is the field itself ("dexterous manipulation"
    # in a dexterous-hand corpus): "apply X to <the whole field>" is not a topic, so it is not paired.
    max_problem_share: float = 0.05
    field_problem_ratio: float = 3.0
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    persist_unfiltered: bool = False


@dataclass
class Candidate:
    kind: str
    comps: list[int]
    title: str
    statement: str
    paradigm_id: int | None = None
    finding_id: int | None = None
    extra_evidence: int = 0
    evidence: dict = field(default_factory=dict)

    @property
    def signature(self) -> str:
        return self.kind + ":" + "-".join(str(c) for c in sorted(self.comps))


def _pairable_problems(ctx: FeatureContext, cfg: GenerationConfig) -> np.ndarray:
    ok = _field_ok(ctx, cfg)
    fw = _field_words(ctx, cfg)
    return ok & np.array([_is_specific(ctx.view.concepts[p][1], fw) for p in ctx.P], dtype=bool)


def _field_ok(ctx: FeatureContext, cfg: GenerationConfig) -> np.ndarray:
    v = ctx.view
    n = max(1, len(v.papers))
    sup = np.array([v.support[p] for p in ctx.P], dtype=float)
    if len(sup) < 5:
        return np.ones(len(sup), dtype=bool)
    fifth = float(np.sort(sup)[::-1][4])
    field_wide = (sup / n > cfg.max_problem_share) & (sup >= cfg.field_problem_ratio * max(1.0, fifth))
    return ~field_wide


FILLER_HEADS = frozenset("""policy policies approach model method framework task learning system representation
planner controller strategy technique algorithm network agent""".split())


def _field_words(ctx: FeatureContext, cfg: GenerationConfig) -> set[str]:
    """Words of the field-wide problem(s), e.g. {dexterous, manipulation} in a dexterous-hand corpus."""
    wide = ~_field_ok(ctx, cfg)
    return {w for j in np.where(wide)[0] for w in ctx.view.concepts[ctx.P[j]][1].split()}


def _is_specific(key: str, field_words: set[str]) -> bool:
    """False for concepts made only of field words and filler ("manipulation policy", "learning dexterous
    manipulation", "dexterous" in a dexterous-hand corpus): pairing them says nothing."""
    from rae.core.text import STOPWORDS
    from rae.extract.lexicon import GENERIC_MODIFIERS

    toks = [t for t in key.split() if t not in STOPWORDS]
    filler = field_words | GENERIC_MODIFIERS | FILLER_HEADS
    return bool(toks) and not all(t in filler for t in toks)


def _specific_methods(ctx: FeatureContext, cfg: GenerationConfig) -> np.ndarray:
    fw = _field_words(ctx, cfg)
    return np.array([_is_specific(ctx.view.concepts[m][1], fw) for m in ctx.M], dtype=bool)


def _near_ok(ctx: FeatureContext, cfg: GenerationConfig) -> np.ndarray:
    if cfg.max_near_cooc is None:
        return np.ones_like(ctx.NEAR, dtype=bool)
    return ctx.NEAR <= cfg.max_near_cooc


def _pairs(ctx: FeatureContext, cfg: GenerationConfig) -> Iterator[Candidate]:
    v = ctx.view
    if not ctx.M or not ctx.P:
        return
    C, PL = ctx.C_MP, ctx.plaus
    mask = ((C <= cfg.max_pair_cooc) & (ctx.T_MP <= cfg.max_pair_cooc) & (PL > 0) & _near_ok(ctx, cfg)
            & _pairable_problems(ctx, cfg)[None, :] & _specific_methods(ctx, cfg)[:, None])
    idx = np.argwhere(mask)
    order = np.argsort(-PL[mask])[: cfg.max_candidates]
    for o in order:
        i, j = idx[o]
        m, p = ctx.M[i], ctx.P[j]
        yield Candidate(
            "method_problem", [m, p],
            f"Applying {v.name(m)} to {v.name(p)}",
            f"Investigate whether {v.name(m)} (used in {v.support[m]} papers) can address {v.name(p)} "
            f"({v.support[p]} papers); the two have been combined in {int(C[i, j])} paper(s) so far.",
        )


OBJECT_FILLER = frozenset("""hand robot arm sensor gripper manipulator device system object platform actuator motor
finger glove skin soft human user""".split())


def _specific_objects(ctx: FeatureContext, cfg: GenerationConfig) -> np.ndarray:
    """Objects that narrow a topic: not in more than ``max_object_share`` of papers and not only field words
    plus a generic object noun ("dexterous hands", "sensor", "arm" say nothing in a dexterous-hand corpus)."""
    v = ctx.view
    n = max(1, len(v.papers))
    share_ok = n < 1000  # shares are noisy on small corpora
    fw = _field_words(ctx, cfg) | OBJECT_FILLER
    return np.array([(share_ok or v.support[o] / n <= cfg.max_object_share) and _is_specific(v.concepts[o][1], fw)
                     for o in ctx.O], dtype=bool)


def _triples(ctx: FeatureContext, cfg: GenerationConfig, top_pairs: list[Candidate]) -> Iterator[Candidate]:
    v = ctx.view
    if not ctx.O:
        return
    C_PO = v.incidence(ctx.P, ctx.O)
    ok = _specific_objects(ctx, cfg)
    sup_o = np.sqrt(np.maximum(1.0, np.array([v.support[o] for o in ctx.O], dtype=float)))
    for cand in top_pairs[: cfg.triple_beam]:
        m, p = cand.comps
        row = C_PO[ctx.pi[p]]
        spec = np.where(ok & (row >= 2), row / sup_o, 0.0)  # objects typical *of this problem*, not of the field
        for k in np.argsort(-spec)[: cfg.objects_per_pair]:
            if spec[k] <= 0:
                break
            o = ctx.O[k]
            if v.cooc(m, p, o) or set.intersection(*v.mention_papers([m, p, o]).values()):
                continue
            yield Candidate(
                "method_problem_object", [m, p, o],
                f"{v.name(m)} for {v.name(p)} on {v.name(o)}",
                f"{v.name(p)} on {v.name(o)} is studied in {int(row[k])} papers, none of which uses {v.name(m)}.",
            )


def _combinations(ctx: FeatureContext, cfg: GenerationConfig) -> Iterator[Candidate]:
    v = ctx.view
    if len(ctx.M) < 2 or not ctx.P:
        return
    C_MM = v.incidence(ctx.M, ctx.M)
    ok = _pairable_problems(ctx, cfg)
    for j, p in enumerate(ctx.P):
        if not ok[j]:
            continue
        col = ctx.C_MP[:, j]
        top = [i for i in np.argsort(-col)[: cfg.methods_per_problem] if col[i] >= 2]
        for a, b in combinations(top, 2):
            if C_MM[a, b] > 0:
                continue
            m1, m2 = ctx.M[a], ctx.M[b]
            if set.intersection(*v.mention_papers([m1, m2, p]).values()):
                continue
            yield Candidate(
                "method_combination", [m1, m2, p],
                f"Combining {v.name(m1)} and {v.name(m2)} for {v.name(p)}",
                f"Both {v.name(m1)} ({int(col[a])} papers) and {v.name(m2)} ({int(col[b])} papers) address "
                f"{v.name(p)}, but no paper combines them.",
            )


def _family_papers(s: Session, snapshot_id: int) -> dict[int, set[int]]:
    """Paradigm id -> papers of its family (all active sibling paradigms under the same parent)."""
    pars = list(s.scalars(select(Paradigm).where(Paradigm.snapshot_id == snapshot_id, Paradigm.level == 1)))
    own: dict[int, set[int]] = {p.id: set() for p in pars}
    for pid, par_id in s.execute(select(PaperParadigm.paper_id, PaperParadigm.paradigm_id)
                                 .where(PaperParadigm.paradigm_id.in_(list(own)))):
        own[par_id].add(pid)
    fam: dict[int | None, set[int]] = {}
    for p in pars:
        fam.setdefault(p.parent_id, set()).update(own[p.id])
    return {p.id: (fam[p.parent_id] if p.parent_id is not None else own[p.id]) for p in pars}


def _paradigm_transfers(s: Session, snapshot_id: int, ctx: FeatureContext, cfg: GenerationConfig) -> Iterator[Candidate]:
    v = ctx.view
    specific = _specific_methods(ctx, cfg)
    family = _family_papers(s, snapshot_id)
    for par in s.scalars(select(Paradigm).where(Paradigm.snapshot_id == snapshot_id, Paradigm.level == 1,
                                                Paradigm.status == "active")):
        # the paradigm's core method: its most typical *specific* method ("VLA", not "manipulation policy")
        meths = [x["concept_id"] for x in (par.signature or {}).get("method", [])
                 if x["concept_id"] in ctx.mi and specific[ctx.mi[x["concept_id"]]]]
        if not meths:
            continue
        m = meths[0]
        i = ctx.mi[m]
        fam = family.get(par.id, set())
        own = {x["concept_id"] for x in (par.signature or {}).get("problem", [])}
        row = ctx.plaus[i].copy()
        row[ctx.C_MP[i] > 0] = 0
        row[ctx.T_MP[i] > cfg.max_pair_cooc] = 0
        row[~_near_ok(ctx, cfg)[i]] = 0
        row[~_pairable_problems(ctx, cfg)] = 0
        n = 0
        for j in np.argsort(-row):
            if row[j] <= 0 or n >= cfg.per_paradigm:
                break
            p = ctx.P[j]
            if p in own:
                continue
            pp = v.concept_papers.get(p, set())
            if fam and len(pp & fam) < cfg.min_transfer_context * max(1, len(pp)):
                continue  # the problem lives in another part of the field
            n += 1
            yield Candidate(
                "paradigm_transfer", [m, p],
                f"Transferring the '{par.label}' paradigm to {v.name(p)}",
                f"The paradigm '{par.label}' ({par.size} papers, core method {v.name(m)}) has not been applied "
                f"to {v.name(p)}.", paradigm_id=par.id,
            )


def _from_findings(s: Session, snapshot_id: int, view: CorpusView) -> Iterator[Candidate]:
    for f in s.scalars(select(Finding).where(Finding.snapshot_id == snapshot_id,
                                             Finding.kind.in_(["contradiction", "missing_mechanism", "transfer"]))):
        cids = [c for c in f.concept_ids if c in view.concepts]
        if len(cids) < 2:
            continue
        a, b = view.name(cids[0]), view.name(cids[1])
        n_ev = sum(len(x) for x in f.evidence.values() if isinstance(x, list))
        if f.kind == "contradiction":
            title = f"Resolving conflicting evidence: does {a} improve {b}?"
        elif f.kind == "missing_mechanism":
            title = f"Why does {a} improve {b}? A mechanistic account"
        else:
            title = f"Cross-domain transfer of {a} to {b}"
        yield Candidate(f.kind, cids, title, f.description, finding_id=f.id, extra_evidence=n_ev,
                        evidence={"finding": f.evidence})


def component_evidence(view: CorpusView, comps: list[int], k: int = 5) -> dict[str, list[int]]:
    out = {}
    for c in comps:
        papers = sorted(view.concept_papers.get(c, ()), key=lambda p: (view.papers[p].published_date or date.min, p),
                        reverse=True)
        out[str(c)] = papers[:k]
    return out


def generate_topics(s: Session, snapshot_id: int, view: CorpusView, cfg: GenerationConfig | None = None,
                    ctx: FeatureContext | None = None) -> dict:
    cfg = cfg or GenerationConfig()
    ctx = ctx or FeatureContext(view, cfg.min_support)
    s.execute(delete(Topic).where(Topic.snapshot_id == snapshot_id))
    stats = {"enumerated_pairs": int(len(ctx.M) * len(ctx.P)), "methods": len(ctx.M), "problems": len(ctx.P),
             "objects": len(ctx.O), "generated": 0, "inserted": 0}
    seen: set[str] = set()
    buf: list[dict] = []

    def emit(c: Candidate) -> float | None:
        if c.signature in seen:
            return None
        seen.add(c.signature)
        stats["generated"] += 1
        feats = ctx.features(c.kind, c.comps, c.extra_evidence)
        total, parts = score(feats, cfg.weights)
        tier = 2 if feats["min_support"] >= cfg.min_support and (feats["plausibility"] > 0) else 0
        if tier == 0 and not cfg.persist_unfiltered:
            return total
        ev = {"component_papers": component_evidence(view, c.comps), **c.evidence}
        buf.append({
            "snapshot_id": snapshot_id, "kind": c.kind, "signature": c.signature, "title": c.title,
            "statement": c.statement,
            "components": [{"concept_id": x, "type": view.type_of(x), "name": view.name(x),
                            "support": view.support[x]} for x in c.comps],
            "paradigm_id": c.paradigm_id, "finding_id": c.finding_id, "tier": tier, "features": feats,
            "scores": parts, "total_score": total, "confidence": feats["confidence"],
            "simhash": simhash(c.title), "evidence": ev,
        })
        if len(buf) >= 5000:
            flush()
        return total

    def flush() -> None:
        if buf:
            s.execute(insert(Topic), buf)
            stats["inserted"] += len(buf)
            buf.clear()

    pair_scored: list[tuple[float, Candidate]] = []
    for c in _pairs(ctx, cfg):
        t = emit(c)
        if t is not None:
            pair_scored.append((t, c))
    pair_scored.sort(key=lambda x: -x[0])
    for gen in (_triples(ctx, cfg, [c for _, c in pair_scored]), _combinations(ctx, cfg),
                _paradigm_transfers(s, snapshot_id, ctx, cfg), _from_findings(s, snapshot_id, view)):
        for c in gen:
            if stats["generated"] >= cfg.max_candidates:
                break
            emit(c)
    flush()
    s.flush()
    return stats
