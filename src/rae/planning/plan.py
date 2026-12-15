"""Research plans and minimal validation experiments for high-scoring topics.

The deterministic planner assembles the plan from the corpus: background papers, baselines, datasets and
metrics are all real items connected to the topic's components in the knowledge graph. An optional LLM pass
rewrites the narrative but may only cite paper ids it was given (anything else is stripped)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from rae.core.corpus import CorpusView
from rae.db.models import Paper, ResearchPlan, Snapshot, Topic
from rae.llm.client import LLMClient
from rae.llm.providers import LLMUnavailable


def _paper_ref(s: Session, pid: int) -> dict[str, Any]:
    p = s.get(Paper, pid)
    return {"paper_id": pid, "title": p.title, "year": p.year, "url": p.url, "doi": p.doi, "is_demo": p.is_demo}


def _neighbours(view: CorpusView, cids: list[int], type_: str, exclude: set[int], k: int,
                specific: bool = False, near: list[int] | None = None, min_co: int = 1,
                prefer_named: bool = False, related: list[int] | None = None) -> list[tuple[int, int]]:
    """Concepts of ``type_`` that co-occur with ``cids``. ``specific`` ranks by co-papers / sqrt(support), so
    that "deep learning" does not beat a named baseline that is used on exactly this problem; ``near``
    prefers concepts sharing a word stem with those concepts ("grasp success rate" for "stable grasping");
    ``related`` prefers concepts that also co-occur with those concepts (for baselines: methods used on the
    problem that are discussed alongside the proposed method, i.e. its direct competitors)."""
    papers: set[int] = set()
    for c in cids:
        papers |= view.concept_papers.get(c, set())
    counts: dict[int, int] = {}
    for pid in papers:
        for c in view.paper_concepts.get(pid, ()):
            if c not in exclude and view.type_of(c) == type_:
                counts[c] = counts.get(c, 0) + 1
    stems = {w[:5] for c in (near or []) for w in view.concepts[c][1].split() if len(w) > 3}
    rel_papers: set[int] = set()
    for c in related or []:
        rel_papers |= view.concept_papers.get(c, set())

    def rank(item: tuple[int, int]) -> float:
        c, n = item
        r = n / np.sqrt(max(1, view.support[c])) if specific else float(n)
        if stems and {w[:5] for w in view.concepts[c][1].split()} & stems:
            r *= 3.0
        if rel_papers:  # papers discussing c together with the proposed method (anywhere, not on this problem)
            r *= 1.0 + len(view.concept_papers.get(c, set()) & rel_papers)
        disp = view.name(c)
        if prefer_named and (any(ch.isupper() for ch in disp[1:]) or any(ch.isdigit() for ch in disp)):
            r *= 2.0  # "YCB", "DexGraspNet", "Isaac Gym" over "demonstrations"
        return -r

    items = [(c, n) for c, n in counts.items() if n >= min_co]
    return sorted(items, key=rank)[:k]


def _informative(view: CorpusView, c: int) -> bool:
    """False for names made only of generic words ("policy learning", "dynamic model", "demonstrations")."""
    from rae.extract.lexicon import GENERIC, GENERIC_MODIFIERS
    from rae.topics.generate import FILLER_HEADS

    toks = view.concepts[c][1].split()
    return bool(toks) and not all(t in GENERIC or t in GENERIC_MODIFIERS or t in FILLER_HEADS for t in toks)


# Heads that name a property, not a measurement ("dexterity", "diversity", "contact" were picked as the primary
# metric in round 11), and the single words that are measurements on their own.
PROPERTY_HEADS = {"contact", "dexterity", "diversity", "compliance", "performance", "sample", "energy", "safety"}
SINGLE_WORD_METRICS = {"accuracy", "latency", "precision", "recall", "throughput", "error", "errors", "rmse"}
# Collection nouns: "demonstrations", "spiral trajectories", "5-shot demonstrations" are not datasets unless
# they carry a name ("DexGraspNet", "YCB objects", "OakInk2 demonstrations").
COLLECTION_HEADS = {"demonstrations", "demonstration", "trajectories", "trajectory", "datasets", "dataset", "data",
                    "episodes", "samples", "videos", "recordings"}


def _dataset_ok(view: CorpusView, c: int) -> bool:
    disp = view.name(c)
    toks = view.concepts[c][1].split()
    if not toks or toks[-1] not in COLLECTION_HEADS:
        return _informative(view, c)
    words = disp.split()
    return any(any(ch.isupper() for ch in w[1:]) or (w[:1].isupper() and any(ch.isdigit() for ch in w))
               or (w.isupper() and len(w) > 1) for w in words)


def _metric_ok(view: CorpusView, c: int) -> bool:
    """A usable metric: a short noun phrase ending in a measure word, seen in at least two papers
    ("grasp success rate"), not a clause fragment ("coordinating contacts", "grasp stability affect real-time")."""
    from rae.core.text import NOUN_GERUNDS, VERBS
    from rae.extract.lexicon import HEADS

    toks = view.concepts[c][1].split()
    if not 1 <= len(toks) <= 4 or view.support.get(c, 0) < 2:
        return False
    if toks[-1] not in HEADS["variable"] or toks[-1] in PROPERTY_HEADS:
        return False
    if len(toks) == 1 and toks[0] not in SINGLE_WORD_METRICS:  # "contact", "force" alone are not measurable
        return False
    return not any(t in VERBS or (t.endswith("ing") and t not in NOUN_GERUNDS) for t in toks)


def _problem_profile(view: CorpusView, cids: list[int]) -> set[int]:
    out: set[int] = set()
    for c in cids:
        for pid in view.concept_papers.get(c, set()):
            out |= {x for x in view.paper_concepts.get(pid, ()) if view.type_of(x) == "problem"}
    return out


def _substitutes(view: CorpusView, methods: list[int], candidates: list[tuple[int, int]], ok) -> list[tuple[int, int]]:
    """Methods used on the target problem whose other problems overlap most with the proposed method's
    (Jaccard over the problems each is applied to): its substitutes, when no paper names the two together."""
    mine = _problem_profile(view, methods)
    scored = []
    for c, n in candidates:
        if not ok(c):
            continue
        theirs = _problem_profile(view, [c])
        j = len(mine & theirs) / max(1, len(mine | theirs))
        if j > 0:
            scored.append((j, c, n))
    scored.sort(key=lambda x: -x[0])
    return [(c, n) for _, c, n in scored[:2]]


def deterministic_plan(s: Session, topic: Topic, view: CorpusView) -> dict[str, Any]:
    comps = topic.components
    cids = [c["concept_id"] for c in comps]
    by_type: dict[str, list[dict]] = {}
    for c in comps:
        by_type.setdefault(c["type"], []).append(c)
    problems = [c["concept_id"] for c in by_type.get("problem", [])] or cids
    methods = [c["concept_id"] for c in by_type.get("method", [])]
    exclude = set(cids)
    # baselines: methods actually used on this problem by several papers (not one-off names)
    rel = methods or None
    inf = lambda c: _informative(view, c)  # noqa: E731
    on_problem = (_neighbours(view, problems, "method", exclude, 15, specific=True, min_co=2, related=rel)
                  or _neighbours(view, problems, "method", exclude, 15, related=rel))
    # the closest alternative to the proposed method: discussed alongside it elsewhere AND used on this problem
    prob_papers = set().union(*(view.concept_papers.get(p, set()) for p in problems)) if problems else set()
    alternatives = [(c, n) for c, n in _neighbours(view, methods, "method", exclude, 30, specific=True)
                    if inf(c) and view.concept_papers.get(c, set()) & prob_papers] if methods else []
    if methods and not alternatives:  # never named together: fall back to methods that solve the same problems
        alternatives = _substitutes(view, methods, _neighbours(view, problems, "method", exclude, 60), inf)
    # generic names ("policy learning", "dynamic model") are not baselines anyone can run: leave them out
    baselines = alternatives[:2] + [x for x in on_problem if inf(x[0]) and x[0] not in {a for a, _ in alternatives[:2]}]
    baselines = baselines[:5]
    # only named datasets / benchmarks / simulators; none found -> the plan says data must be collected
    datasets = [x for x in _neighbours(view, problems, "dataset", exclude, 30, prefer_named=True, related=rel)
                if _dataset_ok(view, x[0])][:5]
    metrics = [x for x in _neighbours(view, problems, "variable", exclude, 40, near=problems)
               if _metric_ok(view, x[0])][:5]
    theories = _neighbours(view, methods or cids, "theory", exclude, 3)
    background = []
    for c in cids:
        for pid in (topic.evidence or {}).get("component_papers", {}).get(str(c), [])[:3]:
            if pid in view.papers:
                background.append(_paper_ref(s, pid))
    feats = topic.features or {}
    risks = []
    if feats.get("n_datasets", 0) < 1 or not datasets:
        risks.append("No dataset/benchmark is linked to the target problem in the corpus; data collection may be needed.")
    if feats.get("near_cooc", 0) >= 1:
        risks.append(f"Closely related variants are already combined in up to {int(feats['near_cooc'])} paper(s) "
                     "(broader/narrower names of the same method or problem): check them before starting.")
    if feats.get("recent_competitors", 0) >= 3:
        risks.append(f"{int(feats['recent_competitors'])} recent papers combine the method with closely related problems (competition).")
    if feats.get("plausibility", 0) < 0.2:
        risks.append("Weak structural evidence that the components fit together; treat as exploratory.")
    if feats.get("cooc_text", 0) == 0 and feats.get("near_cooc", 0) == 0 and methods:
        risks.append(f"Novelty is judged on the {len(view.papers)} title/abstract records in this corpus only: run a "
                     "targeted search (arXiv, Semantic Scholar, the last two conference cycles) before committing.")
    if (topic.confidence or 0) < 0.4:
        risks.append("Low confidence: components are thinly supported in the extracted corpus.")
    name = lambda x: view.name(x)  # noqa: E731
    d0 = name(datasets[0][0]) if datasets else "a small self-collected dataset"
    ok_metrics = [x for x, _ in metrics if _metric_ok(view, x)]
    # success is what a minimal experiment can show; prefer a success measure when the problem has one
    ok_metrics.sort(key=lambda x: "success" not in view.concepts[x][1].split())
    m0 = name(ok_metrics[0]) if ok_metrics else "task success rate"
    b = [name(x) for x, _ in baselines[:2]] or ["the strongest method in the background papers"]
    mvx = {
        "goal": f"Falsify or support the core hypothesis of '{topic.title}' with the smallest credible experiment.",
        "setup": f"Implement {', '.join(c['name'] for c in by_type.get('method', [])) or 'the proposed approach'} "
                 f"on {d0}.",
        "baselines": b,
        "primary_metric": m0,
        "ablation": "Remove the transferred component (revert to the baseline pipeline) and compare.",
        "success_criterion": f"Statistically meaningful improvement in {m0} over {b[0]} across >= 3 seeds.",
        "kill_criterion": f"No improvement in {m0} over {b[0]} after the minimal experiment -> deprioritise.",
    }
    return {
        "title": topic.title,
        "hypothesis": topic.statement,
        "components": comps,
        "background_papers": background,
        "baselines": [{"concept_id": x, "name": name(x), "co_papers": n,
                       "role": ("closest alternative to the proposed method" if (x, n) in alternatives[:2]
                                else "used on this problem")} for x, n in baselines],
        "datasets": [{"concept_id": x, "name": name(x), "co_papers": n} for x, n in datasets],
        "metrics": [{"concept_id": x, "name": name(x), "co_papers": n} for x, n in metrics],
        "theory_tools": [{"concept_id": x, "name": name(x), "co_papers": n} for x, n in theories],
        "minimal_validation_experiment": mvx,
        "risks": risks,
        "score_basis": {"total_score": topic.total_score, "confidence": topic.confidence, "features": feats},
        "provenance": "deterministic: all items are drawn from the snapshot's corpus and knowledge graph",
    }


PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "motivation": {"type": "string"},
        "research_questions": {"type": "array", "items": {"type": "string"}},
        "approach": {"type": "string"},
        "experiment_steps": {"type": "array", "items": {"type": "string"}},
        "expected_risks": {"type": "array", "items": {"type": "string"}},
        "cited_paper_ids": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["motivation", "research_questions", "approach", "experiment_steps", "expected_risks",
                 "cited_paper_ids"],
    "additionalProperties": False,
}


def llm_refine(plan: dict[str, Any], llm: LLMClient) -> dict[str, Any]:
    allowed = {p["paper_id"] for p in plan["background_papers"]}
    prompt = (
        "Refine this research plan into a concise, rigorous proposal. Use ONLY the information given. "
        "You may cite only the paper_ids listed under background_papers. Do not invent results, numbers, "
        "datasets or citations.\n\n" + __import__("json").dumps(plan, default=str)[:30000]
    )
    out = llm.complete_json("plan", "You are a careful research advisor.", prompt, PLAN_SCHEMA)
    cited = [i for i in out.get("cited_paper_ids", []) if i in allowed]
    dropped = [i for i in out.get("cited_paper_ids", []) if i not in allowed]
    out["cited_paper_ids"] = cited
    if dropped:
        out["dropped_unverified_citations"] = dropped
    return out


def make_plan(s: Session, topic_id: int, use_llm: bool = False, llm: LLMClient | None = None) -> ResearchPlan:
    topic = s.get(Topic, topic_id)
    if topic is None:
        raise ValueError("topic not found")
    snap = s.get(Snapshot, topic.snapshot_id)
    view = CorpusView.load(s, snap.domain_id, cutoff=snap.cutoff_date)
    content = deterministic_plan(s, topic, view)
    generator = "deterministic"
    if use_llm:
        llm = llm or LLMClient()
        try:
            content["llm_refinement"] = llm_refine(content, llm)
            generator = f"deterministic+llm:{llm.provider.model}"
        except LLMUnavailable as e:
            content["llm_refinement"] = {"skipped": str(e)}
    plan = ResearchPlan(topic_id=topic.id, generator=generator, content=content)
    s.add(plan)
    topic.tier = max(topic.tier, 4)
    s.commit()
    return plan
