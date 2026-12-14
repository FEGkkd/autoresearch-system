"""LLM providers. The engine works fully without an LLM (``none``); LLMs add semantic depth only."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx

from rae.config import Settings, get_settings


class LLMUnavailable(RuntimeError):
    pass


class LLMRefusal(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    model: str


class NullProvider:
    name = "none"

    def __init__(self, settings: Settings | None = None) -> None:
        self.model = "none"

    def complete_json(self, system: str, prompt: str, schema: dict[str, Any], max_tokens: int) -> LLMResult:
        raise LLMUnavailable("No LLM provider configured (RAE_LLM_PROVIDER=none); deterministic mode only.")


class AnthropicProvider:
    """Claude via the official Anthropic SDK, with JSON-schema structured output.

    Credentials resolve the SDK's usual way (ANTHROPIC_API_KEY, or an `ant auth login` profile)."""

    name = "anthropic"

    def __init__(self, settings: Settings | None = None) -> None:
        import anthropic  # optional dependency: pip install .[anthropic]

        self.s = settings or get_settings()
        self.model = self.s.llm_model
        kwargs: dict[str, Any] = {}
        if self.s.llm_api_key:
            kwargs["api_key"] = self.s.llm_api_key
        if self.s.llm_base_url:
            kwargs["base_url"] = self.s.llm_base_url
        self.client = anthropic.Anthropic(**kwargs)
        self._anthropic = anthropic

    def complete_json(self, system: str, prompt: str, schema: dict[str, Any], max_tokens: int) -> LLMResult:
        # Server-side refusal fallback is enabled by default for current Claude models.
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.s.llm_effort, "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            raise LLMRefusal(f"model declined: {getattr(resp.stop_details, 'category', None)}")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("LLM output truncated at max_tokens; raise RAE_LLM_MAX_TOKENS")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        return LLMResult(text, resp.usage.input_tokens, resp.usage.output_tokens, resp.model)


class OpenAICompatibleProvider:
    """Any OpenAI-compatible chat endpoint, e.g. a local Ollama / vLLM / LM Studio server."""

    name = "openai_compatible"

    def __init__(self, settings: Settings | None = None, transport: httpx.BaseTransport | None = None) -> None:
        self.s = settings or get_settings()
        if not self.s.llm_base_url:
            raise LLMUnavailable("RAE_LLM_BASE_URL is required for openai_compatible (e.g. http://localhost:11434/v1)")
        self.model = self.s.llm_model
        headers = {"Authorization": f"Bearer {self.s.llm_api_key}"} if self.s.llm_api_key else {}
        self.http = httpx.Client(base_url=self.s.llm_base_url.rstrip("/"), headers=headers, timeout=300,
                                 transport=transport)

    def complete_json(self, system: str, prompt: str, schema: dict[str, Any], max_tokens: int) -> LLMResult:
        body = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system + "\nReply with JSON only, matching this JSON schema:\n"
                 + json.dumps(schema)},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        r = self.http.post("/chat/completions", json=body)
        r.raise_for_status()
        data = r.json()
        usage = data.get("usage") or {}
        return LLMResult(
            data["choices"][0]["message"]["content"],
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
            data.get("model", self.model),
        )
