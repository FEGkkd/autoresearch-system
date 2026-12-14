"""SYNTHETIC demo corpus. Clearly labelled: every title starts with "[DEMO]", every record has
``is_demo=True``, source "demo", and the domain name starts with "DEMO". It exists only to exercise the
pipeline offline; it says nothing about the real literature and must never be presented as such.

The generator plants a temporal structure (some method x problem combinations only "unlock" in later
years) so that backtests on the demo corpus have something to find."""

from __future__ import annotations

import random
from datetime import date, timedelta

import numpy as np
from sqlalchemy.orm import Session

from rae.db.models import Domain
from rae.ingest.service import IngestStats, get_or_create_domain, upsert_paper
from rae.sources.base import RawPaper

DEMO_DOMAIN = "DEMO: synthetic embodied-AI corpus"

METHODS = ["diffusion policy", "transformer policy", "model predictive controller", "reinforcement learning",
           "imitation learning", "graph neural network", "domain randomization", "vision-language model",
           "neural radiance field", "tactile representation learning", "contrastive pretraining",
           "trajectory optimization"]
PROBLEMS = ["dexterous manipulation", "legged locomotion", "object grasping", "visual navigation",
            "cloth folding", "peg insertion", "sim-to-real transfer", "long-horizon planning",
            "human-robot collaboration", "6-DoF pose estimation"]
OBJECTS = ["multi-fingered hand", "quadruped robot", "humanoid robot", "deformable objects",
           "articulated objects", "mobile manipulator"]
DATASETS = ["DemoGrasp dataset", "DemoNav benchmark", "DemoSim simulator", "DemoCloth dataset"]
VARIABLES = ["success rate", "sample efficiency", "robustness", "tracking error", "inference latency"]
THEORIES = ["convergence guarantee", "Lyapunov stability analysis"]


def _latent(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.normal(size=(n, 3))


def generate(n_per_year: int = 60, years: tuple[int, int] = (2016, 2025), seed: int = 7) -> list[RawPaper]:
    rng = np.random.default_rng(seed)
    pyr = random.Random(seed)
    Lm, Lp, Lo = _latent(len(METHODS), rng), _latent(len(PROBLEMS), rng), _latent(len(OBJECTS), rng)
    aff = 1 / (1 + np.exp(-(Lm @ Lp.T)))
    # each method has an introduction year; some affine combos are locked until a later year
    intro = {i: years[0] + int(rng.integers(0, 5)) for i in range(len(METHODS))}
    unlock = np.full(aff.shape, years[0])
    hi = np.argwhere(aff > 0.75)
    for k in rng.permutation(len(hi))[: max(1, len(hi) // 3)]:
        i, j = hi[k]
        unlock[i, j] = years[0] + 5 + int(rng.integers(0, 4))
    out: list[RawPaper] = []
    n = 0
    for y in range(years[0], years[1] + 1):
        allowed = np.zeros_like(aff)
        for i in range(len(METHODS)):
            if intro[i] <= y:
                allowed[i] = (unlock[i] <= y) * aff[i] ** 3
        if allowed.sum() == 0:
            continue
        probs = (allowed / allowed.sum()).ravel()
        for _ in range(n_per_year):
            n += 1
            i, j = np.unravel_index(rng.choice(len(probs), p=probs), allowed.shape)
            m, p = METHODS[i], PROBLEMS[j]
            o = OBJECTS[int(np.argmax(Lo @ Lp[j] + rng.normal(scale=0.8, size=len(OBJECTS))))]
            d = DATASETS[(j + int(rng.integers(0, 2))) % len(DATASETS)]
            v = VARIABLES[int(rng.integers(0, len(VARIABLES)))]
            neg = rng.random() < 0.12
            sents = [
                f"{p.capitalize()} with {o} remains challenging.",
                f"We propose a new {m} for {p}.",
                f"We evaluate on the {d} and a real {o}.",
                (f"Results show that the {m} fails to improve {v} over baselines." if neg else
                 f"Results show that the {m} improves {v} over baselines."),
            ]
            if rng.random() < 0.15:
                sents.append(f"We prove a {THEORIES[int(rng.integers(0, 2))]} for the {m}.")
            day = date(y, 1, 1) + timedelta(days=pyr.randint(0, 364))
            out.append(RawPaper(
                source="demo", source_id=f"demo:{n:05d}",
                title=f"[DEMO] {m.title()} for {p.title()} on {o.title()} ({n})",
                abstract=" ".join(sents), authors=[f"Demo Author {n}"], published_date=day,
                url=None, extra={"synthetic": True},
            ))
    return out


def seed_demo(s: Session, n_per_year: int = 60, seed: int = 7) -> tuple[Domain, IngestStats]:
    dom = get_or_create_domain(s, DEMO_DOMAIN, "Synthetic corpus for offline demos and tests. NOT real papers.",
                               {"demo": "synthetic"}, is_demo=True)
    stats = IngestStats()
    for rp in generate(n_per_year=n_per_year, seed=seed):
        upsert_paper(s, dom, rp, stats, is_demo=True)
        stats.fetched += 1
    s.commit()
    return dom, stats
