"""Head-noun lexicons used by the deterministic extractor. Domain packs can extend these
(see ``rae.extract.lexicon.extend``)."""

from __future__ import annotations

HEADS: dict[str, set[str]] = {
    "method": {
        "learning", "policy", "policies", "network", "networks", "transformer", "transformers", "diffusion",
        "controller", "controllers", "optimization", "algorithm", "algorithms", "framework", "architecture",
        "planner", "planners", "estimator", "distillation", "regression", "search", "sampling", "encoder",
        "decoder", "attention", "representation", "representations", "embedding", "embeddings", "prior",
        "priors", "loss", "objective", "mpc", "rl", "il", "model", "models", "pipeline", "module", "method",
        "approach", "technique", "strategy", "scheme", "curriculum", "augmentation", "pretraining",
        "fine-tuning", "finetuning", "tuning", "vla", "vlm", "vlms", "llm", "llms", "imitation", "cloning",
        "teleoperation", "randomization", "identification", "filter", "filtering", "solver", "graph",
        "field", "fields", "flow", "matching", "tokenizer", "agent",
    },
    "problem": {
        "manipulation", "grasping", "grasp", "grasps", "navigation", "locomotion", "assembly", "insertion",
        "planning", "tracking", "estimation", "recognition", "detection", "segmentation", "reconstruction",
        "perception", "transfer", "generalization", "exploration", "localization", "mapping", "slam",
        "reasoning", "control", "retargeting", "imitation", "alignment", "prediction", "forecasting",
        "synthesis", "rearrangement", "pushing", "picking", "placing", "folding", "walking", "balancing",
        "interaction", "collaboration", "coordination", "adaptation", "gap", "shift", "ambiguity",
        "uncertainty", "occlusion", "sparsity", "scarcity", "bottleneck", "challenge", "challenges",
        "problem", "problems", "task", "tasks",
    },
    "object": {
        "robot", "robots", "hand", "hands", "gripper", "grippers", "arm", "arms", "manipulator",
        "manipulators", "humanoid", "humanoids", "quadruped", "quadrupeds", "drone", "drones", "uav", "uavs",
        "vehicle", "vehicles", "object", "objects", "tool", "tools", "cloth", "garment", "garments", "food",
        "scene", "scenes", "legged", "exoskeleton", "prosthesis", "finger", "fingers", "soft", "rope",
        "cable", "cables", "deformable", "articulated", "household", "kitchen", "warehouse", "human",
        "humans", "user", "users", "operator", "operators", "platform", "platforms", "embodiment",
        "embodiments",
    },
    "dataset": {
        "dataset", "datasets", "benchmark", "benchmarks", "simulator", "simulators", "suite", "corpus",
        "demonstrations", "trajectories", "environment", "environments", "testbed", "gym", "sim",
    },
    "theory": {
        "theorem", "theory", "bound", "bounds", "guarantee", "guarantees", "convergence", "lyapunov", "regret",
        "analysis", "proof", "complexity", "certificate", "certificates", "invariance", "equivariance",
    },
    "variable": {
        "rate", "rates", "accuracy", "error", "errors", "efficiency", "robustness", "latency", "cost",
        "costs", "performance", "safety", "stability", "success", "reward", "rewards", "return", "time",
        "throughput", "precision", "recall", "smoothness", "energy", "force", "forces", "torque", "speed",
        "velocity", "sample", "variance", "diversity", "fidelity", "dexterity", "compliance", "contact",
    },
}

# Modifiers that carry no content ("prior approaches", "significant challenges", "robotic techniques").
GENERIC_MODIFIERS = {
    "existing", "prior", "previous", "state-of-the-art", "state", "art", "sota", "various", "open", "promising",
    "robotic", "robot", "industrial", "end-to-end", "primary", "main", "traditional", "conventional", "current",
    "recent", "novel", "new", "proposed", "different", "many", "several", "significant", "key", "major",
    "important", "specific", "general", "overall", "common", "typical", "standard", "basic", "simple", "complex",
    "advanced", "modern", "classical", "effective", "efficient", "practical", "potential", "possible", "further",
    "additional", "other", "certain", "particular", "relevant", "critical", "fundamental", "remaining", "real",
    "real-world", "world", "future", "emerging", "innovative", "unified", "comprehensive", "holistic",
    "background", "objectives", "multiple", "diverse", "broad", "wide", "large", "small", "high", "low",
}
# Phrases that are too generic to be useful concepts on their own.
GENERIC = {
    "method", "methods", "approach", "approaches", "framework", "model", "models", "system", "systems",
    "task", "tasks", "problem", "problems", "performance", "result", "results", "data", "experiment",
    "experiments", "paper", "work", "policy", "policies", "robot", "robots", "object", "objects",
    "challenge", "challenges", "algorithm", "technique", "strategy", "module", "pipeline", "environment",
    "environments", "time", "cost", "analysis", "agent", "scene", "user", "users", "human", "humans",
    "state", "art", "state-of-the-art", "baseline", "baselines", "real world", "real-world", "simulation",
    "network", "learning", "control", "field", "graph", "sample", "success", "error", "rate", "set",
    "objective", "objectives", "loss", "gap", "gaps", "interaction", "interactions", "techniques",
    "strategies", "solution", "solutions", "architecture", "architectures", "design", "designs", "tool", "tools",
    "application", "applications", "fields", "area", "areas", "domain", "domains", "issue", "issues",
    "limitation", "limitations", "difficulty", "difficulties", "aspect", "aspects", "factor", "factors",
    "way", "ways", "capability", "capabilities", "ability", "abilities", "requirement", "requirements",
    "dataset", "datasets", "benchmark", "benchmarks", "simulator", "demonstrations", "trajectories", "suite",
    "suites", "manipulation", "grasp", "grasping", "hand", "hands", "finger", "fingers", "platform", "platforms",
    "frameworks", "representation", "representations", "optimization", "controller", "controllers",
    "planning", "perception", "prediction", "estimation", "detection", "reasoning", "adaptation",
}


def is_generic(key_tokens: list[str]) -> bool:
    """True if a phrase is only generic modifiers + a generic head (e.g. "prior approaches")."""
    toks = [t for t in key_tokens if t]
    if not toks:
        return True
    *mods, head = toks
    return (head in GENERIC or head in GENERIC_MODIFIERS) and all(m in GENERIC_MODIFIERS for m in mods)


# "environment" heads are settings, not datasets, unless they are clearly simulated/benchmark environments.
SIM_MARKERS = {"simulation", "simulated", "simulator", "sim", "virtual", "gym", "benchmark", "isaac", "mujoco",
               "pybullet", "sapien", "maniskill", "robosuite", "habitat"}


def extend(type_: str, heads: set[str]) -> None:
    HEADS.setdefault(type_, set()).update(h.lower() for h in heads)
