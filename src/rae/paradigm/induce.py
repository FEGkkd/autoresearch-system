"""Paradigm induction: cluster papers by their research-element profile into a two-level hierarchy
(families -> paradigms), label clusters by their distinctive elements, and support merge / split."""

from __future__ import annotations

import logging
from collections import Counter, defaultdict

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans, MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from rae.core.corpus import CorpusView
from rae.core.text import content_tokens
from rae.db.models import PaperParadigm, Paradigm

log = logging.getLogger(__name__)

TYPE_WEIGHT = {"method": 3, "problem": 3, "theory": 2, "object": 2, "dataset": 1, "variable": 1}
SIG_TYPES = ("method", "problem", "object", "theory", "dataset", "variable")


def paper_tokens(view: CorpusView) -> tuple[list[int], list[list[str]]]:
    pids = sorted(view.papers)
    docs: list[list[str]] = []
    by_paper: dict[int, list[str]] = defaultdict(list)
    for e in view.elements:
        if e.concept_id is not None and e.type in TYPE_WEIGHT:
            by_paper[e.paper_id].extend([f"{e.type[0]}:{e.concept_id}"] * TYPE_WEIGHT[e.type])
    for pid in pids:
        toks = list(by_paper.get(pid, []))
        toks += [f"w:{w}" for w in content_tokens(view.papers[pid].title)]
        docs.append(toks)
    return pids, docs


def embed(docs: list[list[str]], dims: int = 100) -> tuple[np.ndarray, TfidfVectorizer, object]:
    vec = TfidfVectorizer(analyzer=lambda d: d, min_df=2 if len(docs) > 50 else 1, sublinear_tf=True)
    X = vec.fit_transform(docs)
    k = max(2, min(dims, X.shape[1] - 1, X.shape[0] - 1))
    if X.shape[1] > k + 1:
        svd = TruncatedSVD(n_components=k, random_state=0)
        Z = svd.fit_transform(X)
    else:
        Z = X.toarray()
    return normalize(Z), vec, X


def cluster(Z: np.ndarray, k: int) -> np.ndarray:
    n = Z.shape[0]
    k = max(1, min(k, n))
    if k == 1:
        return np.zeros(n, dtype=int)
    if n <= 4000:
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)
    return MiniBatchKMeans(n_clusters=k, random_state=0, n_init=3, batch_size=2048).fit_predict(Z)


def describe(view: CorpusView, members: list[int], all_df: Counter, n_total: int) -> dict:
    """Distinctive concepts per element type (class-based TF-IDF) and top title words."""
    tf: dict[str, Counter] = {t: Counter() for t in SIG_TYPES}
    words: Counter = Counter()
    for pid in members:
        seen = set()
        for c in view.paper_concepts.get(pid, ()):
            t = view.type_of(c)
            if t in tf and c not in seen:
                tf[t][c] += 1
                seen.add(c)
        words.update(set(content_tokens(view.papers[pid].title)))
    sig: dict[str, list[dict]] = {}
    for t, cnt in tf.items():
        scored = []
        for c, f in cnt.items():
            idf = np.log((1 + n_total) / (1 + all_df[c])) + 1
            scored.append((f / max(1, len(members)) * idf, c, f))
        scored.sort(reverse=True)
        sig[t] = [{"concept_id": c, "name": view.name(c), "count": f} for _, c, f in scored[:6] if f >= 1]
    top_words = [w for w, _ in words.most_common(8)]
    return {"signature": sig, "top_terms": top_words}


def make_label(sig: dict) -> str:
    m = sig.get("method") or []
    p = sig.get("problem") or []
    o = sig.get("object") or []
    parts = []
    if m:
        parts.append(m[0]["name"])
    if p:
        parts.append(p[0]["name"])
    if o and len(parts) < 2:
        parts.append(o[0]["name"])
    return " × ".join(parts) if parts else "unlabelled"


def _absorb_singleton_families(fam: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Average linkage leaves outlier paradigms as one-member families that just repeat the paradigm.
    Attach each of them to the family whose centroid is closest (cosine), keeping at least two families."""
    fam = fam.copy()
    while True:
        sizes = Counter(fam.tolist())
        singles = [f for f, n in sizes.items() if n == 1]
        if not singles or len(sizes) <= 2:
            return fam
        f = singles[0]
        i = int(np.where(fam == f)[0][0])
        others = [g for g in sizes if g != f and sizes[g] > 1] or [g for g in sizes if g != f]
        cn = centroids / np.maximum(1e-12, np.linalg.norm(centroids, axis=1, keepdims=True))
        fc = {g: cn[fam == g].mean(axis=0) for g in others}
        fam[i] = max(others, key=lambda g: float(cn[i] @ fc[g]))


def induce_paradigms(s: Session, snapshot_id: int, view: CorpusView, target_count: int = 40,
                     families: int | None = None) -> dict:
    s.execute(delete(Paradigm).where(Paradigm.snapshot_id == snapshot_id))
    pids, docs = paper_tokens(view)
    usable = [i for i, d in enumerate(docs) if d]
    if len(usable) < 4:
        return {"paradigms": 0, "families": 0, "note": "too few papers with extracted elements"}
    pids = [pids[i] for i in usable]
    docs = [docs[i] for i in usable]
    Z, _, _ = embed(docs)
    k = min(target_count, max(2, len(pids) // 5))
    labels = cluster(Z, k)
    sil = float(silhouette_score(Z, labels)) if 1 < len(set(labels)) < len(pids) else None

    all_df: Counter = Counter({c: len(ps) for c, ps in view.concept_papers.items()})
    n_total = len(view.papers)
    centroids = np.vstack([Z[labels == c].mean(axis=0) for c in range(labels.max() + 1)])

    # level-0 families over cluster centroids
    nf = families or max(2, int(round(np.sqrt(len(centroids)))))
    nf = min(nf, len(centroids))
    fam = (AgglomerativeClustering(n_clusters=nf, linkage="average", metric="cosine").fit_predict(centroids)
           if len(centroids) > nf > 1 else np.zeros(len(centroids), dtype=int))
    fam = _absorb_singleton_families(fam, centroids)
    fam_rows: dict[int, Paradigm] = {}
    for f in sorted(set(fam)):
        members = [pids[i] for i in range(len(pids)) if fam[labels[i]] == f]
        d = describe(view, members, all_df, n_total)
        row = Paradigm(snapshot_id=snapshot_id, level=0, label=make_label(d["signature"]),
                       top_terms=d["top_terms"], signature=d["signature"], size=len(members))
        s.add(row)
        fam_rows[f] = row
    s.flush()
    n_par = 0
    for c in range(labels.max() + 1):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            continue
        members = [pids[i] for i in idx]
        d = describe(view, members, all_df, n_total)
        sims = Z[idx] @ centroids[c]
        reps = [pids[idx[j]] for j in np.argsort(-sims)[:5]]
        row = Paradigm(snapshot_id=snapshot_id, level=1, parent_id=fam_rows[fam[c]].id,
                       label=make_label(d["signature"]), top_terms=d["top_terms"], signature=d["signature"],
                       size=len(members), representative_paper_ids=reps)
        s.add(row)
        s.flush()
        for j, i in enumerate(idx):
            s.add(PaperParadigm(paper_id=pids[i], paradigm_id=row.id, weight=float(sims[j])))
        n_par += 1
    s.flush()
    return {"paradigms": n_par, "families": len(fam_rows), "silhouette": sil, "papers_clustered": len(pids)}


# --------------------------------------------------------------------------- editing operations


def _members(s: Session, pid: int) -> list[int]:
    return list(s.scalars(select(PaperParadigm.paper_id).where(PaperParadigm.paradigm_id == pid)))


def _refresh(s: Session, view: CorpusView, p: Paradigm) -> None:
    members = _members(s, p.id)
    d = describe(view, members, Counter({c: len(x) for c, x in view.concept_papers.items()}), len(view.papers))
    p.signature, p.top_terms, p.label, p.size = d["signature"], d["top_terms"], make_label(d["signature"]), len(members)


def merge_paradigms(s: Session, view: CorpusView, keep_id: int, merge_id: int) -> Paradigm:
    keep, other = s.get(Paradigm, keep_id), s.get(Paradigm, merge_id)
    if keep is None or other is None or keep.snapshot_id != other.snapshot_id:
        raise ValueError("both paradigms must exist in the same snapshot")
    existing = set(_members(s, keep.id))
    for pp in s.scalars(select(PaperParadigm).where(PaperParadigm.paradigm_id == other.id)).all():
        if pp.paper_id in existing:
            s.delete(pp)
        else:
            pp.paradigm_id = keep.id
    other.status, other.size = "merged", 0
    other.description = f"merged into paradigm {keep.id}"
    s.flush()
    _refresh(s, view, keep)
    return keep


def split_paradigm(s: Session, view: CorpusView, paradigm_id: int, k: int = 2) -> list[Paradigm]:
    p = s.get(Paradigm, paradigm_id)
    if p is None:
        raise ValueError("paradigm not found")
    members = _members(s, p.id)
    if len(members) < 2 * k:
        raise ValueError(f"paradigm has {len(members)} papers; too few to split into {k}")
    sub = CorpusView(view.domain_id, view.cutoff, {i: view.papers[i] for i in members if i in view.papers},
                     [e for e in view.elements if e.paper_id in set(members)], view.concepts)
    pids, docs = paper_tokens(sub)
    Z, _, _ = embed(docs, dims=min(50, len(pids) - 1))
    labels = KMeans(n_clusters=k, random_state=0, n_init=10).fit_predict(Z)
    children = []
    for c in range(k):
        child = Paradigm(snapshot_id=p.snapshot_id, level=p.level, parent_id=p.parent_id, label="", size=0)
        s.add(child)
        s.flush()
        for i, pid in enumerate(pids):
            if labels[i] == c:
                s.add(PaperParadigm(paper_id=pid, paradigm_id=child.id, weight=1.0))
        s.flush()
        _refresh(s, view, child)
        child.description = f"split from paradigm {p.id}"
        children.append(child)
    for pp in s.scalars(select(PaperParadigm).where(PaperParadigm.paradigm_id == p.id)).all():
        s.delete(pp)
    p.status, p.size = "split", 0
    s.flush()
    return children
