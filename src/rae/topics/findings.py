"""Discovery of research gaps, contradictions, missing mechanisms and transfer opportunities.
Every finding cites the paper ids / element ids it is based on."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from sqlalchemy import delete
from sqlalchemy.orm import Session

from rae.core.corpus import CorpusView
from rae.db.models import Finding


@dataclass
class FindingData:
    kind: str
    description: str
    concept_ids: list[int]
    evidence: dict = field(default_factory=dict)
    strength: float = 0.0


def conclusion_claims(view: CorpusView) -> dict[tuple[int, int], dict[int, list[tuple[int, int]]]]:
    """(method_cid, variable_cid) -> {polarity: [(paper_id, conclusion_element_id)]}.

    A claim is a conclusion sentence with non-zero polarity that mentions the variable inside the
    sentence span; the method is any method concept the same paper is about."""
    by_paper_vars: dict[int, list] = defaultdict(list)
    by_paper_methods: dict[int, set[int]] = defaultdict(set)
    for e in view.elements:
        if e.type == "variable" and e.concept_id is not None:
            by_paper_vars[e.paper_id].append(e)
        elif e.type == "method" and e.concept_id is not None:
            by_paper_methods[e.paper_id].add(e.concept_id)
    out: dict[tuple[int, int], dict[int, list[tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
    for e in view.elements:
        if e.type != "conclusion" or e.polarity == 0:
            continue
        for v in by_paper_vars.get(e.paper_id, []):
            if v.field == e.field and e.char_start <= v.char_start and v.char_end <= e.char_end:
                for m in by_paper_methods.get(e.paper_id, ()):
                    out[(m, v.concept_id)][e.polarity].append((e.paper_id, e.id))
    return out


def find_contradictions(view: CorpusView, min_each: int = 2, min_minority: float = 0.25) -> list[FindingData]:
    """A contradiction needs >= ``min_each`` distinct papers on each side and a minority share of at least
    ``min_minority`` (a few negative results among many positive ones are noise, not a controversy)."""
    res = []
    for (m, v), pol in conclusion_claims(view).items():
        pos, neg = pol.get(1, []), pol.get(-1, [])
        npos, nneg = len({p for p, _ in pos}), len({p for p, _ in neg})
        if npos >= min_each and nneg >= min_each and min(npos, nneg) / (npos + nneg) >= min_minority:
            res.append(FindingData(
                "contradiction",
                f"Conflicting evidence on whether '{view.name(m)}' improves '{view.name(v)}': "
                f"{len(pos)} positive vs {len(neg)} negative findings.",
                [m, v],
                {"positive": [{"paper_id": p, "element_id": e} for p, e in pos[:10]],
                 "negative": [{"paper_id": p, "element_id": e} for p, e in neg[:10]]},
                strength=min(len(pos), len(neg)) / (len(pos) + len(neg)),
            ))
    return sorted(res, key=lambda f: -f.strength)


def find_missing_mechanisms(view: CorpusView, min_positive: int = 2) -> list[FindingData]:
    theory = set(view.concepts_of_type("theory"))
    res = []
    for (m, v), pol in conclusion_claims(view).items():
        pos = pol.get(1, [])
        papers = {p for p, _ in pos}
        if len(papers) < min_positive:
            continue
        # does any paper connect this method with a theory element?
        m_papers = view.concept_papers.get(m, set())
        theory_papers = {p for p in m_papers if view.paper_concepts.get(p, set()) & theory}
        if theory_papers:
            continue
        res.append(FindingData(
            "missing_mechanism",
            f"{len(papers)} papers report that '{view.name(m)}' improves '{view.name(v)}', but none of the "
            f"{len(m_papers)} papers on '{view.name(m)}' offers a theoretical/mechanistic account.",
            [m, v], {"positive": [{"paper_id": p, "element_id": e} for p, e in pos[:10]]},
            strength=float(1 - np.exp(-len(papers) / 3)),
        ))
    return sorted(res, key=lambda f: -f.strength)


def find_structural_gaps(view: CorpusView, min_support: int = 3, top: int = 200) -> list[FindingData]:
    """Method x problem pairs that never co-occur although both are well supported and share neighbours."""
    M = view.concepts_of_type("method", min_support)
    P = view.concepts_of_type("problem", min_support)
    if not M or not P:
        return []
    C = view.incidence(M, P)
    # second-order similarity: methods that address similar problems
    Pn = C / np.maximum(1, np.linalg.norm(C, axis=0, keepdims=True))
    Mn = C / np.maximum(1, np.linalg.norm(C, axis=1, keepdims=True))
    pred = (Mn @ Mn.T) @ C + C @ (Pn.T @ Pn)
    res = []
    idx = np.argwhere(C == 0)
    scores = pred[C == 0]
    order = np.argsort(-scores)[:top]
    mx = float(scores.max()) if len(scores) else 1.0
    for o in order:
        i, j = idx[o]
        if scores[o] <= 0:
            break
        m, p = M[i], P[j]
        res.append(FindingData(
            "gap",
            f"'{view.name(m)}' ({view.support[m]} papers) has never been applied to '{view.name(p)}' "
            f"({view.support[p]} papers) although related methods/problems are connected.",
            [m, p], {"method_papers": sorted(view.concept_papers[m])[:5], "problem_papers": sorted(view.concept_papers[p])[:5]},
            strength=float(scores[o] / mx) if mx else 0.0,
        ))
    return res


def find_transfers(source: CorpusView, target: CorpusView, min_support: int = 3, top: int = 100) -> list[FindingData]:
    """Cross-domain transfer: methods established in ``source`` but absent from ``target`` for problems that
    both domains share (matched by canonical concept key)."""
    tkeys = {target.concepts[c][1]: c for c in target.concepts}
    shared_problems = [c for c in source.concepts_of_type("problem", min_support)
                       if source.concepts[c][1] in tkeys and target.support[tkeys[source.concepts[c][1]]] >= 1]
    res = []
    for m in source.concepts_of_type("method", min_support):
        mkey = source.concepts[m][1]
        if mkey in tkeys and target.support[tkeys[mkey]] > 0:
            continue
        for p in shared_problems:
            n = len(source.cooc(m, p))
            if n >= 2:
                res.append(FindingData(
                    "transfer",
                    f"'{source.name(m)}' addresses '{source.name(p)}' in the source domain ({n} papers) but is absent "
                    f"from the target domain, which also studies '{source.name(p)}'.",
                    [m, tkeys[source.concepts[p][1]]],
                    {"source_papers": sorted(source.cooc(m, p))[:10], "source_domain_id": source.domain_id},
                    strength=float(1 - np.exp(-n / 3)),
                ))
    return sorted(res, key=lambda f: -f.strength)[:top]


def persist_findings(s: Session, snapshot_id: int, view: CorpusView, min_support: int = 3) -> dict[str, int]:
    s.execute(delete(Finding).where(Finding.snapshot_id == snapshot_id))
    all_f = (find_structural_gaps(view, min_support) + find_contradictions(view)
             + find_missing_mechanisms(view))
    for f in all_f:
        s.add(Finding(snapshot_id=snapshot_id, kind=f.kind, description=f.description,
                      concept_ids=f.concept_ids, evidence=f.evidence, strength=f.strength))
    s.flush()
    out: dict[str, int] = defaultdict(int)
    for f in all_f:
        out[f.kind] += 1
    return dict(out)
