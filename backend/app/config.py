"""
Typed application settings (Phase 2).

Every setting comes from an environment variable (or the project-root `.env`).
Pydantic validates types at startup, so a typo like OLLAMA_TIMEOUT_SECONDS=abc
fails immediately with a clear error instead of crashing on the first request.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from typing import Annotated

from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# backend/app/config.py -> project root is two levels above backend/
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",  # .env also holds Docker/Grafana settings the backend doesn't use
    )

    # ----- Ollama ---------------------------------------------------------------
    ollama_base_url: str = "http://localhost:11434"
    ollama_timeout_seconds: float = 120.0
    ollama_max_retries: int = 2  # retries on connection errors / 5xx, NOT on timeouts
    # Comma-separated in .env; NoDecode stops pydantic-settings from trying to parse
    # it as JSON, and the validator below splits it into a list.
    candidate_models: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["qwen2.5:3b", "llama3.2:3b", "mistral:7b"])
    evaluator_model: str = "gemma3:4b"
    embedding_model: str = "nomic-embed-text"
    default_temperature: float = 0.0
    default_seed: int = 42
    max_output_tokens: int = 512
    # How many model calls may run at once. On a laptop, >1 mostly queues inside
    # Ollama anyway; raising it is a Phase 13 experiment.
    max_concurrent_model_calls: int = 2

    # ----- Evaluation -------------------------------------------------------------
    # Pass/fail thresholds per evaluator (JSON in .env). Hallucination is "lower is
    # better": it passes when the unsupported-claim rate is <= its threshold.
    eval_thresholds_json: str = Field(
        default='{"correctness": 0.6, "correctness_llm": 0.7, "faithfulness": 0.7, "relevance": 0.7, '
        '"hallucination": 0.2, "context_precision": 0.5, "context_recall": 0.6, "response_quality": 0.6, '
        '"expected_behavior": 1.0, "non_empty": 1.0, "prompt_injection": 1.0, "context_retention": 0.7}'
    )
    online_eval_enabled: bool = True
    online_eval_sample_rate: float = 1.0  # 1.0 = judge every request; production often uses 0.05-0.2
    online_eval_workers: int = 1
    online_eval_queue_size: int = 100

    # ----- Langfuse -----------------------------------------------------------------
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "http://localhost:3000"
    # URL your BROWSER uses to open Langfuse (differs from base_url inside Docker).
    langfuse_public_url: str = "http://localhost:3000"
    langfuse_environment: str = "local"

    # ----- Other dashboards (only used to build links) ------------------------------
    grafana_public_url: str = "http://localhost:3001"
    prometheus_public_url: str = "http://localhost:9090"

    # ----- API ----------------------------------------------------------------------
    rate_limit_per_minute: int = 60  # per client IP; 0 disables
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["http://localhost:5173", "http://localhost:8080"])
    data_dir: Path = PROJECT_ROOT / "data"
    log_level: str = "INFO"
    pricing_file: Path = PROJECT_ROOT / "config" / "pricing.json"

    @field_validator("candidate_models", "cors_origins", mode="before")
    @classmethod
    def _split_csv(cls, v: object) -> object:
        if isinstance(v, str):
            v = v.strip()
            if v.startswith("["):
                return json.loads(v)
            return [s.strip() for s in v.split(",") if s.strip()]
        return v

    # ----- derived ------------------------------------------------------------------
    @property
    def eval_thresholds(self) -> dict[str, float]:
        return {k: float(v) for k, v in json.loads(self.eval_thresholds_json).items()}

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "lab.sqlite"

    @property
    def chroma_path(self) -> Path:
        return self.data_dir / "chroma"


@lru_cache
def get_settings() -> Settings:
    """Single cached Settings instance. Tests call get_settings.cache_clear()."""
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    return s
