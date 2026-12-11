"""
ModelGateway (Phase 2, instrumented in Phases 4 and 8).

The ONE place where model calls happen. Every call through here automatically:
  1. waits for a concurrency slot (protects a laptop from overload),
  2. opens a Langfuse *generation* nested in the current trace,
  3. calls the adapter (with retries/timeouts handled inside the adapter),
  4. records Prometheus metrics (latency histogram, tokens, errors, cost),
  5. never raises: it returns a CallOutcome with either a result or an error,
     so one failing model can't break a three-model comparison.

Putting instrumentation in a single choke point is the main design lesson:
features built later (RAG, agent, judge) get tracing and metrics for free.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..logging_config import get_logger
from ..observability import metrics as m
from ..observability.tracing import Tracer
from ..pricing import estimate_cost_usd
from .base import ChatMessage, GenerationParams, GenerationResult, ModelAdapter, ModelError

log = get_logger(__name__)


@dataclass
class CallOutcome:
    model: str
    result: GenerationResult | None
    error: str | None
    error_reason: str | None
    latency_s: float
    cost_usd: float | None
    observation_id: str | None
    trace_id: str | None

    @property
    def ok(self) -> bool:
        return self.result is not None


class ModelGateway:
    def __init__(self, adapter: ModelAdapter, tracer: Tracer, pricing_file: Path, max_concurrency: int) -> None:
        self.adapter = adapter
        self.tracer = tracer
        self.pricing_file = pricing_file
        self._sem = asyncio.Semaphore(max_concurrency)

    async def call(
        self,
        model: str,
        messages: list[ChatMessage],
        params: GenerationParams,
        *,
        purpose: str = "answer",
        name: str | None = None,
        prompt: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> CallOutcome:
        gen_name = name or f"{purpose}:{model}"
        model_params = {"temperature": params.temperature, "max_tokens": params.max_tokens, "seed": params.seed}
        with self.tracer.observation(
            gen_name,
            as_type="generation",
            model=model,
            input=[msg.model_dump() for msg in messages],
            model_parameters=model_params,
            prompt=prompt,
            metadata={"purpose": purpose, **(metadata or {})},
        ) as gen:
            m.LLM_ACTIVE.labels(model).inc()
            started = time.perf_counter()
            try:
                async with self._sem:
                    result = await self.adapter.generate(model, messages, params)
            except ModelError as exc:
                latency = time.perf_counter() - started
                m.LLM_REQUESTS.labels(model, purpose, "error").inc()
                m.LLM_FAILURES.labels(model, exc.reason).inc()
                m.LLM_LATENCY.labels(model, purpose).observe(latency)
                gen.update(level="ERROR", status_message=f"{exc.reason}: {exc}", metadata={"error_reason": exc.reason})
                log.warning("model_call_failed", model=model, purpose=purpose, reason=exc.reason, error=str(exc), latency_s=round(latency, 3))
                return CallOutcome(model, None, str(exc), exc.reason, latency, None, getattr(gen, "id", None), getattr(gen, "trace_id", None))
            finally:
                m.LLM_ACTIVE.labels(model).dec()

            cost = estimate_cost_usd(self.pricing_file, model, result.input_tokens, result.output_tokens)
            m.LLM_REQUESTS.labels(model, purpose, "success").inc()
            m.LLM_LATENCY.labels(model, purpose).observe(result.latency_s)
            m.LLM_TOKENS.labels(model, "input").inc(result.input_tokens)
            m.LLM_TOKENS.labels(model, "output").inc(result.output_tokens)
            if result.tokens_per_second:
                m.LLM_TOKENS_PER_SECOND.labels(model).observe(result.tokens_per_second)
            if cost:
                m.LLM_COST.labels(model).inc(cost)

            gen.update(
                output=result.text,
                usage_details={"input": result.input_tokens, "output": result.output_tokens},
                cost_details={"total": cost} if cost is not None else None,
                metadata={
                    "model_digest": result.model_digest,
                    "finish_reason": result.finish_reason,
                    "load_s": round(result.load_s, 3),
                    "prompt_eval_s": round(result.prompt_eval_s, 3),
                    "generation_s": round(result.generation_s, 3),
                    "tokens_per_second": round(result.tokens_per_second, 2),
                },
                level="WARNING" if result.finish_reason == "length" else None,
                status_message="truncated: hit max_tokens" if result.finish_reason == "length" else None,
            )
            log.info(
                "model_call_finished",
                model=model,
                purpose=purpose,
                latency_s=round(result.latency_s, 3),
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                finish_reason=result.finish_reason,
            )
            return CallOutcome(model, result, None, None, result.latency_s, cost, getattr(gen, "id", None), getattr(gen, "trace_id", None))
