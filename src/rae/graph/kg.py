"""Knowledge graph over research elements: typed concept nodes, paper-evidenced co-occurrence edges."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import networkx as nx
from sqlalchemy import delete
from sqlalchemy.orm import Session

from rae.core.corpus import CorpusView
from rae.db.models import KGEdge

RELATIONS: dict[tuple[str, str], str] = {
    ("method", "problem"): "addresses",
    ("method", "dataset"): "evaluated_on",
    ("method", "object"): "applied_to",
    ("method", "theory"): "grounded_in",
    ("method", "variable"): "affects",
    ("method", "method"): "combined_with",
    ("problem", "object"): "concerns",
    ("problem", "dataset"): "benchmarked_by",
    ("problem", "variable"): "measured_by",
    ("object", "variable"): "characterised_by",
    ("theory", "problem"): "explains",
    ("theory", "variable"): "bounds",
    ("object", "dataset"): "represented_in",
}
ORDER = ("method", "theory", "problem", "object", "dataset", "variable")


def relation_for(t1: str, t2: str) -> tuple[str, bool] | None:
    if (t1, t2) in RELATIONS:
        return RELATIONS[(t1, t2)], False
    if (t2, t1) in RELATIONS:
        return RELATIONS[(t2, t1)], True
    return None


def build_edges(view: CorpusView, min_weight: int = 1, max_evidence: int = 30) -> dict[tuple[int, int, str], list[int]]:
    edges: dict[tuple[int, int, str], list[int]] = defaultdict(list)
    for pid, cs in view.paper_concepts.items():
        for a, b in combinations(sorted(cs), 2):
            r = relation_for(view.type_of(a), view.type_of(b))
            if r is None:
                continue
            rel, swap = r
            src, dst = (b, a) if swap else (a, b)
            edges[(src, dst, rel)].append(pid)
    return {k: v[:max_evidence] if len(v) >= min_weight else v for k, v in edges.items() if len(v) >= min_weight}


def persist_graph(s: Session, snapshot_id: int, view: CorpusView, min_weight: int = 1) -> dict:
    s.execute(delete(KGEdge).where(KGEdge.snapshot_id == snapshot_id))
    edges = build_edges(view, min_weight)
    full = {k: len(view.cooc(k[0], k[1])) for k in edges}
    s.bulk_insert_mappings(
        KGEdge,
        [{"snapshot_id": snapshot_id, "src_concept_id": a, "dst_concept_id": b, "relation": r,
          "weight": float(full[(a, b, r)]), "paper_ids": pids} for (a, b, r), pids in edges.items()],
    )
    s.flush()
    return {"edges": len(edges), "nodes": len({x for k in edges for x in k[:2]})}


def to_networkx(view: CorpusView, min_weight: int = 1) -> nx.Graph:
    g = nx.Graph()
    for cid, (t, _, disp) in view.concepts.items():
        g.add_node(cid, type=t, name=disp, support=view.support[cid])
    for (a, b, rel), _ in build_edges(view, min_weight).items():
        w = len(view.cooc(a, b))
        g.add_edge(a, b, relation=rel, weight=w)
    return g
