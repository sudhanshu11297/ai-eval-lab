"""
Fault injection for Phase 13 ("chaos engineering" in miniature).

`ChaosAdapter` wraps the real adapter. When a fault is switched on for a model
(through POST /api/chaos), calls to that model misbehave in a controlled way, so
you can watch exactly how each failure shows up in logs, Langfuse and Grafana,
and check that the rest of the system degrades gracefully.

Faults are OFF by default and live only in memory (a restart clears them).
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from pydantic import BaseModel

from .base import (
    ChatMessage,
    GenerationParams,
    GenerationResult,
    ModelAdapter,
    ModelEmptyResponseError,
    ModelError,
    ModelInvalidOutputError,
    ModelTimeoutError,
    ModelUnavailableError,
)

FaultMode = Literal["none", "slow", "timeout", "unavailable", "error", "empty", "invalid_output", "hallucinate"]

HALLUCINATION = (
    "According to the official documentation, this feature was introduced in 1987 by the "
    "Apache Foundation and requires at least 64 GB of RAM to run."
)


class Fault(BaseModel):
    mode: FaultMode = "none"
    delay_s: float = 0.0  # used by "slow" (added latency) and "timeout"
    probability: float = 1.0  # fraction of calls affected (0-1)


class ChaosAdapter(ModelAdapter):
    def __init__(self, inner: ModelAdapter) -> None:
        self.inner = inner
        self.provider = inner.provider
        self.faults: dict[str, Fault] = {}
        self._counter = 0

    def set_fault(self, model: str, fault: Fault) -> None:
        if fault.mode == "none":
            self.faults.pop(model, None)
        else:
            self.faults[model] = fault

    def _active(self, model: str) -> Fault | None:
        fault = self.faults.get(model) or self.faults.get("*")
        if not fault:
            return None
        # Deterministic sampling (every Nth call) keeps experiments repeatable.
        self._counter += 1
        if fault.probability < 1.0 and (self._counter % 100) / 100 >= fault.probability:
            return None
        return fault

    async def generate(self, model: str, messages: list[ChatMessage], params: GenerationParams) -> GenerationResult:
        fault = self._active(model)
        if fault is None:
            return await self.inner.generate(model, messages, params)

        match fault.mode:
            case "slow":
                await asyncio.sleep(fault.delay_s or 5)
                result = await self.inner.generate(model, messages, params)
                result.latency_s += fault.delay_s or 5
                return result
            case "timeout":
                await asyncio.sleep(min(fault.delay_s or 2, 30))
                raise ModelTimeoutError(f"[chaos] {model} timed out")
            case "unavailable":
                raise ModelUnavailableError(f"[chaos] {model} is unavailable")
            case "error":
                raise ModelError(f"[chaos] {model} returned HTTP 500")
            case "empty":
                raise ModelEmptyResponseError(f"[chaos] {model} returned an empty response")
            case "invalid_output":
                raise ModelInvalidOutputError(f"[chaos] {model} returned malformed output")
            case "hallucinate":
                result = await self.inner.generate(model, messages, params)
                result.text = HALLUCINATION
                return result
        return await self.inner.generate(model, messages, params)

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        return await self.inner.embed(model, texts)

    async def list_models(self) -> list[dict[str, Any]]:
        return await self.inner.list_models()

    async def health(self) -> dict[str, Any]:
        return await self.inner.health()

    async def aclose(self) -> None:
        await self.inner.aclose()

    def __getattr__(self, item: str) -> Any:  # e.g. running_models() on the Ollama adapter
        return getattr(self.inner, item)
