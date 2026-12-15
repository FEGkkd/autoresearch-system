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
        "embodiments", "grating", "gratings", "sensor", "sensors", "skin", "skins", "glove", "gloves",
        "actuator", "actuators", "tendon", "tendons", "motor", "motors", "prosthetic", "orthosis",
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
    "performance", "system", "theoretical", "mathematical", "conceptual", "computational", "analytical",
    "training", "control", "ai", "ai-based", "level", "high-level", "low-level", "invasive", "minimally",
    "considerable", "increasing", "growing", "extensive", "substantial", "good", "better",
    "superior", "strong", "powerful", "intelligent", "smart", "automated", "automatic", "experimental",
    "numerical", "structural", "physical", "digital", "technical", "technological", "scientific",
    "resulting", "single", "end", "intermediate", "learned", "final", "corresponding", "underlying", "whole",
    "entire", "same", "individual", "original", "initial", "desired", "target", "downstream",
    "gpu", "gpu-accelerated", "accelerated", "parallel", "fast", "scalable", "lightweight",
    "fine-grained", "fine", "grained", "coarse", "coarse-grained", "central", "crucial", "essential",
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
    "attention", "flow", "search", "matching", "sampling", "prior", "filter", "filtering", "embedding",
    "encoder", "decoder", "training", "ai", "rgb", "mapping", "material", "materials",
    "mechanism", "mechanisms", "process", "processes", "concept", "concepts", "principle", "principles",
    "planner", "shift", "shifts", "scarcity", "uncertainty", "uncertainties", "exploration", "coordination",
    "reconstruction", "complexity", "variability", "alignment", "scheme", "schemes", "kinematic", "dynamic",
    "neural", "generative", "embodiment", "embodiments", "operator", "operators", "solver", "solvers",
    "synthesis", "software", "hardware", "toolkit", "library", "package", "code", "gpu",
    "bottleneck", "bottlenecks", "recognition", "segmentation", "identification", "classification",
    "localization", "tracking", "modeling", "modelling",
    # single words too broad to be a research problem on their own ("generalization", "collaboration")
    "generalization", "generalisation", "collaboration", "transfer", "deployment", "evaluation",
    # sentence fragments seen as problems ("balancing the trade-off", "everyday tasks")
    "balancing", "everyday", "daily",
}
# Nouns that add nothing as a modifier of a generic head ("object interaction", "everyday tasks").
VAGUE_NOUN_MODIFIERS = {"object", "objects", "everyday", "daily", "downstream", "various"}
# Evaluative or property words that turn a generic head into a symptom, not a research problem
# ("limited generalization", "inefficient exploration", "covariate shift", "data scarcity", "direct control",
# "high-dimensional control", "precise grasping"). Found by reviewing the top-200 dexterous-hand topics.
# Kept narrow on purpose: "pattern recognition" (sEMG), "zero-shot generalization", "data synthesis",
# "three-dimensional reconstruction" and the "RAPID hand" are real names; the few vague phrases that share
# those words are listed in BLOCKED_KEYS instead.
PROPERTY_MODIFIERS = {"limited", "limiting", "limit", "poor", "insufficient", "inefficient", "inadequate", "lack",
                      "lacking", "reduced", "direct", "covariate", "precise"}

# "<X> control" is a control *method* when X names a control law ("model predictive control", "impedance
# control"); otherwise ("prosthetic hand control") it is a problem.
CONTROL_METHOD_MODIFIERS = {"predictive", "impedance", "admittance", "optimal", "sliding", "mode", "feedforward",
                            "pid", "hybrid", "compliance", "compliant", "servo", "backstepping", "lqr", "mpc",
                            "barrier", "passivity", "reactive", "shared", "residual", "iterative"}

# Named entities that the name pattern would otherwise call methods: materials and body signals are
# objects of study, review protocols are not research methods.
NAMED_TYPES: dict[str, str | None] = {
    **{m: "object" for m in """pdms mxene tpu tpe pla pet pvdf pu cnt cnts ecoflex lce lces sma smas dea deas
       hasel silicone hydrogel graphene agnw agnws pedot pss pi pdms-based""".split()},
    **{m: "object" for m in "emg semg eeg ecog ecg eog fmg mmg imu imus".split()},
    **{m: None for m in "prisma covid covid-19 ieee acm usa cad ros ros2 gpu gpus cpu cuda matlab python".split()},
    **{m: "dataset" for m in "mujoco isaac pybullet sapien maniskill robosuite gazebo genesis drake".split()},
    **{m: "object" for m in """leap allegro shadowhand softhand softhands qbsofthand dexhand robotiq barrett schunk
       fbg fbgs ur5 ur5e franka panda xarm kinova""".split()},
    # finite-element analysis is an analysis tool (theory), not a learning method to pair with a task
    **{m: "theory" for m in "fem fea".split()},
    **{m: None for m in "iot".split()},
}
# Multi-word keys with a fixed type (None = not a concept).
NAMED_PHRASES: dict[str, str | None] = {
    "finite element method": "theory", "finite element analysis": "theory", "finite element": "theory",
    "finite element model": "theory", "finite element simulation": "theory",
    "internet of thing": None, "machine learning": None, "deep learning": None, "artificial intelligence": None,
}


def named_type(key: str) -> tuple[bool, str | None]:
    """(True, type) when the key, or one of its words, has a fixed type."""
    if key in NAMED_PHRASES:
        return True, NAMED_PHRASES[key]
    for w in key.split():
        if w in NAMED_TYPES:
            return True, NAMED_TYPES[w]
    return False, None
# "loss" is a method head only for training objectives ("contrastive loss"), not "limb loss".
NON_ML_LOSS = {"limb", "upper-limb", "upper", "lower", "lower-limb", "hand", "finger", "arm", "weight", "hearing",
               "vision", "sensory", "function", "functional", "data", "packet", "energy", "power", "heat",
               "friction", "grip", "information", "blood", "bone", "muscle", "tissue", "amputation"}
# Canonical keys that the head rules mistype (clinical / generic wording).
BLOCKED_KEYS = {"healthy control", "healthy subject", "limb loss", "upper limb loss", "control group",
                "state of art", "art", "proof of concept",
                # vague symptoms whose words are fine elsewhere (see PROPERTY_MODIFIERS)
                "data scarcity", "data bottleneck", "high dimensional control", "high dimensional robotic control"}


_ADJ_SUFFIXES = ("ous", "al", "ic", "ive", "ary", "ful", "less", "able", "ible", "ar", "ed", "ent", "ant")
_ADJ_WORDS = {"hybrid", "rich", "based", "aware", "free", "robust", "modular", "dexterous", "agile", "safe",
              "smart", "soft", "rigid", "fast", "precise", "general", "unified", "end", "multi", "self"}
_NOUN_EXCEPTIONS = {"signal", "material", "interval", "removal", "retrieval", "arrival", "terminal", "tutorial",
                    "proposal", "manipulator", "actuator", "simulator", "controller", "agent", "gradient",
                    "embedding", "component", "environment", "assessment", "movement", "alignment", "bed",
                    "speed", "feed", "seed", "need", "joint", "point", "tangent", "constant", "variant"}


def adjective_like(tok: str) -> bool:
    """A word that reads as an adjective ("dexterous", "hierarchical", "contact-rich" -> rich)."""
    t = tok.lower()
    if t in _NOUN_EXCEPTIONS:
        return False
    return t in _ADJ_WORDS or (len(t) > 4 and t.endswith(_ADJ_SUFFIXES))


def is_generic(key_tokens: list[str]) -> bool:
    """True if a phrase is only generic modifiers + a generic head (e.g. "prior approaches")."""
    from rae.core.text import STOPWORDS

    toks = [t for t in key_tokens if t and t not in STOPWORDS]
    if not toks:
        return True
    *mods, head = toks
    return (head in GENERIC or head in GENERIC_MODIFIERS) and all(
        m in GENERIC_MODIFIERS or m in VAGUE_NOUN_MODIFIERS or m in PROPERTY_MODIFIERS or m.isdigit() for m in mods)


# "environment" heads are settings, not datasets, unless they are clearly simulated/benchmark environments.
SIM_MARKERS = {"simulation", "simulated", "simulator", "sim", "virtual", "gym", "benchmark", "isaac", "mujoco",
               "pybullet", "sapien", "maniskill", "robosuite", "habitat"}


def extend(type_: str, heads: set[str]) -> None:
    HEADS.setdefault(type_, set()).update(h.lower() for h in heads)
