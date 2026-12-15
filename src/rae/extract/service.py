"""Run extractors over a domain's papers (incremental, parallel, resumable)."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from rae.core.text import canonical_key
from rae.db.models import Concept, DomainPaper, Element, Paper, PaperExtraction
from rae.extract.schema import ExtractedElement, Extractor, PaperText
from rae.plugins import registry

log = logging.getLogger(__name__)


class ConceptIndex:
    """In-memory cache over the concepts table (type, key) -> id."""

    def __init__(self, s: Session) -> None:
        self.s = s
        self.ids: dict[tuple[str, str], int] = {
            (c.type, c.name): c.id for c in s.scalars(select(Concept)).all()
        }

    def get_or_create(self, type_: str, surface: str, hint: str | None = None) -> int | None:
        key = hint or canonical_key(surface)
        if not key or len(key) < 2:
            return None
        k = (type_, key)
        if k in self.ids:
            return self.ids[k]
        disp = display_form(hint or surface)
        c = Concept(type=type_, name=key, display_name=disp[:255], aliases=[surface])
        self.s.add(c)
        self.s.flush()
        self.ids[k] = c.id
        return c.id


def display_form(text: str) -> str:
    """How a concept is shown: title-cased words from a paper title are lowered ("Diffusion Policy" ->
    "diffusion policy", "DexNet" and "RL" stay), and generic tails are dropped ("impedance control
    approaches" -> "impedance control")."""
    from rae.core.text import GENERIC_TAILS, singularize

    words = (text or "").strip().split()
    while len(words) > 1 and singularize(words[-1].lower().strip(".,;:")) in GENERIC_TAILS:
        words.pop()
    words = [w.lower() if w.istitle() else w for w in words]
    return " ".join(words)


def _pending_papers(s: Session, domain_id: int, extractor: Extractor, limit: int | None) -> list[Paper]:
    done = select(PaperExtraction.paper_id).where(
        PaperExtraction.extractor == extractor.name, PaperExtraction.extractor_version == extractor.version
    )
    q = (
        select(Paper)
        .join(DomainPaper, DomainPaper.paper_id == Paper.id)
        .where(DomainPaper.domain_id == domain_id, DomainPaper.excluded.is_(None), Paper.id.not_in(done))
        .order_by(Paper.id)
    )
    if limit:
        q = q.limit(limit)
    return list(s.scalars(q).all())


def run_extraction(s: Session, domain_id: int, extractor: str | Extractor = "rule", limit: int | None = None,
                   workers: int = 4, batch_size: int = 50, extractor_kwargs: dict[str, Any] | None = None) -> dict[str, int]:
    ex: Extractor = (
        registry.get("rae.extractors", extractor)(**(extractor_kwargs or {})) if isinstance(extractor, str) else extractor
    )
    papers = _pending_papers(s, domain_id, ex, limit)
    concepts = ConceptIndex(s)
    stats = {"papers": 0, "elements": 0, "failed": 0}

    def work(p: PaperText) -> tuple[int, list[ExtractedElement] | None, str | None]:
        try:
            return p.paper_id, ex.extract(p), None
        except Exception as e:  # recorded per paper; the run continues
            return p.paper_id, None, f"{type(e).__name__}: {e}"

    for i in range(0, len(papers), batch_size):
        batch = papers[i : i + batch_size]
        texts = [PaperText(p.id, p.title, p.abstract, p.fulltext if p.fulltext_status == "ok" else None) for p in batch]
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            results = list(pool.map(work, texts))
        for pid, els, err in results:
            if els is None:
                s.add(PaperExtraction(paper_id=pid, extractor=ex.name, extractor_version=ex.version,
                                      status="failed", error=err))
                stats["failed"] += 1
                continue
            for e in els:
                cid = None if e.type == "conclusion" else concepts.get_or_create(e.type, e.text, e.canonical_hint)
                s.add(Element(paper_id=pid, concept_id=cid, type=e.type, text=e.text[:512], evidence=e.evidence,
                              field=e.field, char_start=e.char_start, char_end=e.char_end, polarity=e.polarity,
                              confidence=e.confidence, extractor=ex.name, extractor_version=ex.version))
            s.add(PaperExtraction(paper_id=pid, extractor=ex.name, extractor_version=ex.version,
                                  n_elements=len(els), rejected_unverified=getattr(ex, "rejected_by_paper", {}).get(pid, 0)))
            stats["papers"] += 1
            stats["elements"] += len(els)
        s.commit()  # checkpoint per batch
    log.info("extraction %s: %s", ex.name, stats)
    # corpus-level synonym merges; idempotent, so they also run when no paper was pending
    stats.update(merge_acronym_concepts(s))
    stats.update(merge_variant_concepts(s))
    stats.update(merge_type_conflicts(s))
    stats.update(refresh_all_display_names(s))
    return stats


def merge_acronym_concepts(s: Session, min_count: int = 2, min_agreement: float = 0.7) -> dict[str, int]:
    """Corpus-level synonym merge: when papers define an acronym ("vision-language-action (VLA)"), map the
    bare acronym concept used by *other* papers onto the long form, if definitions agree.

    Evidence is untouched: elements keep their text/quote; only the concept link changes."""
    from collections import Counter, defaultdict


    defs: dict[tuple[str, str], Counter] = defaultdict(Counter)
    rows = s.execute(select(Element.text, Element.type, Concept.name).join(Concept, Concept.id == Element.concept_id)
                     .where(func.length(Element.text) <= 10)).all()
    for text, typ, cname in rows:
        if not text or not text[:1].isupper() or len(text) > 10 or " " in text:
            continue
        if sum(c.isupper() for c in text) < 2:
            continue
        if cname != canonical_key(text):  # this paper defined the acronym -> concept is the long form
            defs[(typ, canonical_key(text))][cname] += 1
    concepts = {(c.type, c.name): c for c in s.scalars(select(Concept))}
    merged = 0
    touched: set[int] = set()
    for (typ, acr_key), cnt in defs.items():
        long_key, n = cnt.most_common(1)[0]
        if n < min_count or n / sum(cnt.values()) < min_agreement:
            continue
        src, dst = concepts.get((typ, acr_key)), concepts.get((typ, long_key))
        if src is None or dst is None or src.id == dst.id:
            continue
        if _repoint(s, src, dst):
            merged += 1
            touched.add(dst.id)
    _refresh_display_names(s, touched)
    s.commit()
    return {"acronyms_merged": merged, "acronyms_seen": len(defs)}


def _repoint(s: Session, src: Concept, dst: Concept) -> int:
    """Move all elements of ``src`` to ``dst``. The ``src`` row stays (older snapshots' graph edges and topics
    still refer to it); with no elements left it simply drops out of every new corpus view."""
    from sqlalchemy import update

    n = s.execute(update(Element).where(Element.concept_id == src.id).values(concept_id=dst.id)).rowcount or 0
    if n:
        dst.aliases = sorted(set((dst.aliases or []) + (src.aliases or []) + [src.display_name]))
    return n


VARIANT_TAILS = ("model", "agent", "system", "network", "approach", "method")


def merge_variant_concepts(s: Session) -> dict[str, int]:
    """Merge "<X> model" / "<X> agent" / ... into concept <X> of the same type when <X> is itself a concept
    with elements ("vision language action model" -> "vision language action", "RL agent" -> "RL" ->
    reinforcement learning). Keys are resolved through aliases left by earlier merges."""
    live = {cid for (cid,) in s.execute(select(Element.concept_id).where(Element.concept_id.is_not(None)).distinct())}
    concepts = [c for c in s.scalars(select(Concept)) if c.id in live]
    by_key: dict[tuple[str, str], Concept] = {(c.type, c.name): c for c in concepts}
    for c in concepts:  # alias keys point at the concept that absorbed them
        for a in c.aliases or []:
            by_key.setdefault((c.type, canonical_key(a)), c)
    # orphaned (already merged) concepts: route their key to the absorbing concept too
    for c in s.scalars(select(Concept).where(Concept.id.not_in(live))):
        for a in [c.display_name, *(c.aliases or [])]:
            k = (c.type, canonical_key(a))
            if k in by_key:
                by_key.setdefault((c.type, c.name), by_key[k])
    merged = 0
    touched: set[int] = set()
    for c in concepts:
        toks = c.name.split()
        if len(toks) >= 2 and toks[0] in _MERGEABLE_LEADING:
            # "robot teleoperation" -> "teleoperation", "real-time control" stays unless "time control" exists
            dst = by_key.get((c.type, " ".join(toks[1:])))
            if dst is not None and dst.id != c.id and _repoint(s, c, dst):
                touched.add(dst.id)
                merged += 1
                continue
        if len(toks) < 2 or toks[-1] not in VARIANT_TAILS:
            continue
        rest = toks[:-1]
        if len(rest) == 1 and rest[0].endswith(_ADJ_SUFFIXES):
            continue  # "neural network" is not a kind of "neural"
        dst = by_key.get((c.type, " ".join(rest)))
        if dst is None or dst.id == c.id:
            continue
        if _repoint(s, c, dst):
            touched.add(dst.id)
            merged += 1
    _refresh_display_names(s, touched)
    s.commit()
    return {"variants_merged": merged}


# Leading words that never change what a concept is ("robot teleoperation" = "teleoperation"). Deliberately
# small: "world action model" must not become "action model".
_MERGEABLE_LEADING = {"robot", "robotic", "proposed", "existing", "standard", "conventional", "traditional",
                      "classical", "typical", "novel", "new"}
_ADJ_SUFFIXES = ("ic", "al", "ive", "ous", "ed", "ary", "ful", "less", "able", "ible", "ar")


def merge_type_conflicts(s: Session, min_share: float = 0.7) -> dict[str, int]:
    """One key, one type: when the same canonical key exists as several types (MPC as a method and, from a
    few mistyped sentences, as a problem), elements of the minority types move to the dominant one if it holds
    at least ``min_share`` of the key's elements, or to the fixed type of a named entity ("SoftHand" ->
    object). The element's evidence is unchanged; its type follows the concept."""
    from collections import defaultdict

    from sqlalchemy import update

    from rae.extract.lexicon import named_type

    counts = s.execute(select(Element.concept_id, func.count()).where(Element.concept_id.is_not(None))
                       .group_by(Element.concept_id)).all()
    n_el = dict(counts)
    by_name: dict[str, list[Concept]] = defaultdict(list)
    for c in s.scalars(select(Concept).where(Concept.id.in_(list(n_el)))):
        by_name[c.name].append(c)
    moved = 0
    for name, cs in by_name.items():
        if len(cs) < 2:
            continue
        fixed, ftype = named_type(name)
        total = sum(n_el[c.id] for c in cs)
        if fixed and ftype is not None and any(c.type == ftype for c in cs):
            dst = next(c for c in cs if c.type == ftype)
        else:
            dst = max(cs, key=lambda c: n_el[c.id])
            if n_el[dst.id] / total < min_share:
                continue
        for c in cs:
            if c.id == dst.id:
                continue
            n = s.execute(update(Element).where(Element.concept_id == c.id)
                          .values(concept_id=dst.id, type=dst.type)).rowcount or 0
            if n:
                dst.aliases = sorted(set((dst.aliases or []) + (c.aliases or []) + [c.display_name]))
                moved += 1
    s.commit()
    return {"type_conflicts_merged": moved}


def refresh_all_display_names(s: Session) -> dict[str, int]:
    """Recompute every live concept's display name from its elements (one grouped query)."""
    from collections import Counter, defaultdict

    texts: dict[int, Counter] = defaultdict(Counter)
    for cid, text, n in s.execute(select(Element.concept_id, Element.text, func.count())
                                  .where(Element.concept_id.is_not(None))
                                  .group_by(Element.concept_id, Element.text)):
        texts[cid][text] = n
    changed = 0
    for c in s.scalars(select(Concept).where(Concept.id.in_(list(texts)))):
        best = _best_display(texts[c.id])
        if best and c.display_name != best:
            c.display_name = best[:255]
            changed += 1
    s.commit()
    return {"display_names_changed": changed}


def _best_display(texts) -> str | None:
    """Most frequent surface form, preferring non-shouted text; title case and generic tails removed. An
    acronym is kept as written ("MPC")."""
    if not texts:
        return None
    best = max(texts.items(), key=lambda kv: (not (kv[0].isupper() and len(kv[0]) > 5), kv[1], -len(kv[0])))[0]
    return display_form(best)


def _refresh_display_names(s: Session, concept_ids: set[int]) -> None:
    """After a merge, show the most frequent surface form (preferring non-shouted text), not whichever
    phrase happened to create the concept ("KINEMATIC" for kinematic model)."""
    from collections import Counter

    for cid in concept_ids:
        texts = Counter(t for (t,) in s.execute(select(Element.text).where(Element.concept_id == cid)))
        best = _best_display(texts)
        if best is None:
            continue
        c = s.get(Concept, cid)
        if c is not None and c.display_name != best:
            c.display_name = best[:255]
