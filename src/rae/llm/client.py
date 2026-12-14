"""LLM client: response cache, cost ledger, hard budget guard, retries."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

from rae.config import Settings, get_settings
from rae.core.text import stable_hash
from rae.db.models import LLMCache, LLMCall
from rae.db.session import session_scope
from rae.llm.providers import LLMRefusal, LLMUnavailable
from rae.plugins import registry

log = logging.getLogger(__name__)


class BudgetExceeded(RuntimeError):
    pass


class LLMClient:
    def __init__(self, provider: Any | None = None, settings: Settings | None = None,
                 budget_usd: float | None = None, job_id: int | None = None) -> None:
        self.s = settings or get_settings()
        if provider is None:
            provider = registry.get("rae.llm_providers", self.s.llm_provider)(self.s)
        self.provider = provider
        self.budget_usd = self.s.llm_budget_usd if budget_usd is None else budget_usd
        self.job_id = job_id
        self.spent_usd = 0.0
        self._reserved = 0.0
        self._lock = threading.Lock()
        self.stats = {"calls": 0, "cache_hits": 0, "input_tokens": 0, "output_tokens": 0}

    @property
    def enabled(self) -> bool:
        return getattr(self.provider, "name", "none") != "none"

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.s.llm_input_price_per_mtok + output_tokens * self.s.llm_output_price_per_mtok) / 1e6

    def _worst_case(self, system: str, prompt: str, max_tokens: int) -> float:
        return self.cost((len(system) + len(prompt)) // 3 + 50, max_tokens)

    def complete_json(self, purpose: str, system: str, prompt: str, schema: dict[str, Any],
                      max_tokens: int | None = None, retries: int = 2) -> dict[str, Any]:
        if not self.enabled:
            raise LLMUnavailable("LLM disabled")
        max_tokens = max_tokens or self.s.llm_max_tokens
        key = stable_hash(self.provider.name, self.provider.model, system, prompt, json.dumps(schema, sort_keys=True), n=64)
        with session_scope() as db:
            hit = db.get(LLMCache, key)
            if hit is not None:
                self.stats["cache_hits"] += 1
                db.add(LLMCall(job_id=self.job_id, provider=self.provider.name, model=self.provider.model,
                               purpose=purpose, cache_key=key, cached=True))
                return json.loads(hit.response)
        worst = self._worst_case(system, prompt, max_tokens)
        with self._lock:
            if self.spent_usd + self._reserved + worst > self.budget_usd:
                raise BudgetExceeded(
                    f"LLM budget ${self.budget_usd:.2f} would be exceeded (spent ${self.spent_usd:.4f}, "
                    f"next call worst-case ${worst:.4f})")
            self._reserved += worst
        try:
            last: Exception | None = None
            for attempt in range(retries + 1):
                try:
                    res = self.provider.complete_json(system, prompt, schema, max_tokens)
                    data = json.loads(res.text)
                    break
                except (LLMRefusal, LLMUnavailable):
                    raise
                except Exception as e:  # transient / malformed JSON
                    last = e
                    log.warning("LLM call failed (%s), attempt %d", e, attempt + 1)
                    time.sleep(1.5 * (attempt + 1))
            else:
                raise RuntimeError(f"LLM call failed after retries: {last}")
        finally:
            with self._lock:
                self._reserved -= worst
        c = self.cost(res.input_tokens, res.output_tokens)
        with self._lock:
            self.spent_usd += c
            self.stats["calls"] += 1
            self.stats["input_tokens"] += res.input_tokens
            self.stats["output_tokens"] += res.output_tokens
        with session_scope() as db:
            if db.get(LLMCache, key) is None:
                db.add(LLMCache(key=key, provider=self.provider.name, model=res.model, response=json.dumps(data)))
            db.add(LLMCall(job_id=self.job_id, provider=self.provider.name, model=res.model, purpose=purpose,
                           cache_key=key, input_tokens=res.input_tokens, output_tokens=res.output_tokens,
                           cost_usd=c, cached=False))
        return data
