"""Runtime configuration (environment variables prefixed with ``RAE_``)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAE_", env_file=".env", extra="ignore")

    # "real": only real, source-backed data is used and shown.
    # "demo": synthetic demo corpus is allowed; every demo record is flagged is_demo=True.
    mode: Literal["real", "demo"] = "real"

    database_url: str = "sqlite:///./data/rae.db"
    data_dir: Path = Path("./data")
    cache_dir: Path = Path("./data/cache")

    # HTTP / sources
    http_timeout_s: float = 30.0
    http_max_retries: int = 4
    http_backoff_s: float = 2.0
    contact_email: str | None = Field(
        default=None, description="Optional mailto for OpenAlex polite pool; never sent unless set."
    )
    semantic_scholar_api_key: str | None = None
    openalex_api_key: str | None = None
    user_agent: str = "ResearchAlphaEngine/0.1 (+https://github.com/FEGkkd/autoresearch-system)"

    # LLM
    llm_provider: Literal["none", "anthropic", "openai_compatible"] = "none"
    llm_model: str = "claude-opus-5-5"
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    llm_base_url: str | None = None  # for openai_compatible (Ollama / vLLM / LM Studio ...)
    llm_api_key: str | None = None
    llm_max_tokens: int = 4096
    llm_input_price_per_mtok: float = 4.0
    llm_output_price_per_mtok: float = 20.0
    llm_budget_usd: float = 5.0  # hard cap per process / job
    llm_concurrency: int = 4

    # Pipeline
    workers: int = 4
    paradigm_target_count: int = 40
    min_concept_support: int = 2

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s


def reset_settings_cache() -> None:
    get_settings.cache_clear()
