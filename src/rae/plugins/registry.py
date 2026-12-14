"""Plugin registry. Built-ins are declared as entry points in pyproject.toml; third-party packages can
register more under the same groups (``rae.sources``, ``rae.extractors``, ``rae.llm_providers``) or call
``register`` at runtime."""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import entry_points
from typing import Any

BUILTINS: dict[str, dict[str, str]] = {
    "rae.sources": {
        "arxiv": "rae.sources.arxiv:ArxivSource",
        "openalex": "rae.sources.openalex:OpenAlexSource",
        "semantic_scholar": "rae.sources.semantic_scholar:SemanticScholarSource",
    },
    "rae.extractors": {
        "rule": "rae.extract.rule_extractor:RuleExtractor",
        "llm": "rae.extract.llm_extractor:LLMExtractor",
    },
    "rae.llm_providers": {
        "none": "rae.llm.providers:NullProvider",
        "anthropic": "rae.llm.providers:AnthropicProvider",
        "openai_compatible": "rae.llm.providers:OpenAICompatibleProvider",
    },
}
_runtime: dict[str, dict[str, Any]] = {g: {} for g in BUILTINS}


def register(group: str, name: str, obj: Any) -> None:
    _runtime.setdefault(group, {})[name] = obj


def _load(target: str) -> Any:
    mod, _, attr = target.partition(":")
    return getattr(import_module(mod), attr)


def available(group: str) -> list[str]:
    names = set(BUILTINS.get(group, {})) | set(_runtime.get(group, {}))
    try:
        names |= {ep.name for ep in entry_points(group=group)}
    except Exception:  # pragma: no cover
        pass
    return sorted(names)


def get(group: str, name: str) -> Any:
    if name in _runtime.get(group, {}):
        return _runtime[group][name]
    try:
        for ep in entry_points(group=group):
            if ep.name == name:
                return ep.load()
    except Exception:  # pragma: no cover
        pass
    if name in BUILTINS.get(group, {}):
        return _load(BUILTINS[group][name])
    raise KeyError(f"No plugin '{name}' in group '{group}'. Available: {available(group)}")
