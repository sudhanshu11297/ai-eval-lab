"""
The model-adapter contract (Phase 2).

Everything above this layer (API, evaluators, RAG, agent) talks to models only
through `ModelAdapter`. Adding OpenAI, Anthropic or vLLM later means writing one
new adapter class; nothing else changes. That is what "keep model adapters
modular" means in practice.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field

Role = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    role: Role
    content: str


class GenerationParams(BaseModel):
    temperature: float = 0.0
    seed: int | None = 42
    max_tokens: int = 512
    # A JSON schema: when set, the provider constrains output to valid JSON of this shape.
    json_schema: dict[str, Any] | None = None
    timeout_s: float | None = None  # per-call override of the default timeout


class GenerationResult(BaseModel):
    """Provider-neutral result of ONE model call. These fields are what we trace in
    Langfuse (as a *generation*) and count in Prometheus."""

    model: str
    model_digest: str | None = None  # content hash: pins the exact weights used
    provider: str
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0  # wall clock measured by us (what the user feels)
    load_s: float = 0.0  # provider-reported model load time (cold start)
    prompt_eval_s: float = 0.0  # provider-reported prefill time
    generation_s: float = 0.0  # provider-reported decode time
    finish_reason: str = "unknown"  # "stop" | "length" | ...
    raw: dict[str, Any] = Field(default_factory=dict, exclude=True)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def tokens_per_second(self) -> float:
        return self.output_tokens / self.generation_s if self.generation_s > 0 else 0.0


# ----- Error taxonomy ---------------------------------------------------------------
# Distinct exception types let the API map failures to HTTP codes and let metrics
# count them by `reason` (a small, fixed set of label values).
class ModelError(Exception):
    reason = "error"


class ModelTimeoutError(ModelError):
    reason = "timeout"


class ModelUnavailableError(ModelError):
    reason = "unavailable"  # server down, model not installed


class ModelEmptyResponseError(ModelError):
    reason = "empty_response"


class ModelInvalidOutputError(ModelError):
    reason = "invalid_output"  # e.g. JSON requested, non-JSON returned


class ModelAdapter(ABC):
    provider: str = "abstract"

    @abstractmethod
    async def generate(self, model: str, messages: list[ChatMessage], params: GenerationParams) -> GenerationResult:
        """Run one chat completion. Must raise a ModelError subclass on failure."""

    @abstractmethod
    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text."""

    @abstractmethod
    async def list_models(self) -> list[dict[str, Any]]:
        """Models available from this provider."""

    @abstractmethod
    async def health(self) -> dict[str, Any]:
        """Cheap liveness check."""

    async def aclose(self) -> None:  # pragma: no cover - optional
        return None
