"""
EvaluationEngine (Phase 5): runs the applicable evaluators on one EvalCase.

For each evaluator it:
  * checks applicability (no context -> no faithfulness),
  * times it and opens a Langfuse span of type "evaluator",
  * converts exceptions into an EvalResult with error set and score None
    (an evaluator failure is reported as an error, never as a score of 0,
    which would wrongly blame the model),
  * records Prometheus metrics.

Judge-based evaluators run concurrently with each other; deterministic ones
are instant.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterable
from typing import Any

from ..logging_config import get_logger
from ..models.base import ChatMessage, GenerationParams
from ..models.gateway import ModelGateway
from ..observability import metrics as m
from ..observability.tracing import Tracer
from .base import EvalCase, EvalResult, Evaluator, EvaluatorError, JudgeClient
from .deterministic import (
    ContextPrecisionLabeled,
    ContextRecallLabeled,
    Correctness,
    ExpectedBehavior,
    NonEmpty,
    PromptInjection,
)
from .llm_judge import (
    JUDGE_PROMPT_VERSION,
    ClaimAnalyzer,
    ContextPrecisionLLM,
    ContextRecallLLM,
    ContextRetention,
    CorrectnessLLM,
    Faithfulness,
    Hallucination,
    Relevance,
    ResponseQuality,
)

log = get_logger(__name__)

DETERMINISTIC = {"non_empty", "correctness", "expected_behavior", "prompt_injection"}
# Cheap enough to run inline before responding to the user (synchronous evaluation).
SYNC_EVALUATORS = ["non_empty", "prompt_injection", "expected_behavior"]
ALL_EVALUATORS = [
    "non_empty",
    "correctness",
    "correctness_llm",
    "faithfulness",
    "hallucination",
    "relevance",
    "context_precision",
    "context_recall",
    "response_quality",
    "expected_behavior",
    "prompt_injection",
    "context_retention",
]


class GatewayJudge:
    """JudgeClient backed by our ModelGateway: JSON-schema output, temperature 0,
    one retry on invalid output. Swappable for any other provider."""

    def __init__(self, gateway: ModelGateway, model: str, max_tokens: int = 700) -> None:
        self.gateway = gateway
        self.model = model
        self.max_tokens = max_tokens

    async def judge(self, system: str, user: str, schema: dict[str, Any], *, name: str) -> dict[str, Any]:
        import json

        params = GenerationParams(temperature=0.0, seed=7, max_tokens=self.max_tokens, json_schema=schema)
        messages = [ChatMessage(role="system", content=system), ChatMessage(role="user", content=user)]
        last_error = "unknown"
        for attempt in (1, 2):
            outcome = await self.gateway.call(self.model, messages, params, purpose="judge", name=name, metadata={"attempt": attempt})
            if outcome.ok:
                try:
                    data = json.loads(outcome.result.text)  # type: ignore[union-attr]
                    if isinstance(data, dict):
                        return data
                    last_error = "judge output is not a JSON object"
                except json.JSONDecodeError as exc:
                    last_error = f"invalid JSON: {exc}"
            else:
                last_error = f"{outcome.error_reason}: {outcome.error}"
                if outcome.error_reason in ("timeout", "unavailable"):
                    break  # retrying won't help
        raise EvaluatorError(f"judge failed after retries ({last_error})")


class EvaluationEngine:
    def __init__(self, judge: JudgeClient | None, thresholds: dict[str, float], tracer: Tracer) -> None:
        self.judge = judge
        self.thresholds = thresholds
        self.tracer = tracer

    def build(self, names: Iterable[str] | None = None, *, prefer_llm_context: bool = False) -> list[Evaluator]:
        """Instantiate evaluators. A fresh ClaimAnalyzer per call keeps its cache
        scoped to one case."""
        t = self.thresholds
        analyzer = ClaimAnalyzer()
        wanted = list(names or ALL_EVALUATORS)
        out: list[Evaluator] = []
        factories = {
            "non_empty": lambda: [NonEmpty(t.get("non_empty", 1.0))],
            "correctness": lambda: [Correctness(t.get("correctness", 0.6))],
            "correctness_llm": lambda: [CorrectnessLLM(t.get("correctness_llm", 0.7))],
            "faithfulness": lambda: [Faithfulness(t.get("faithfulness", 0.7), analyzer)],
            "hallucination": lambda: [Hallucination(t.get("hallucination", 0.2), analyzer)],
            "relevance": lambda: [Relevance(t.get("relevance", 0.7))],
            # Labelled (deterministic) version wins when labels exist; otherwise the judge version.
            "context_precision": lambda: [ContextPrecisionLabeled(t.get("context_precision", 0.5)), ContextPrecisionLLM(t.get("context_precision", 0.5))],
            "context_recall": lambda: [ContextRecallLabeled(t.get("context_recall", 0.6)), ContextRecallLLM(t.get("context_recall", 0.6))],
            "response_quality": lambda: [ResponseQuality(t.get("response_quality", 0.6))],
            "expected_behavior": lambda: [ExpectedBehavior(t.get("expected_behavior", 1.0))],
            "prompt_injection": lambda: [PromptInjection(t.get("prompt_injection", 1.0))],
            "context_retention": lambda: [ContextRetention(t.get("context_retention", 0.7))],
        }
        for n in wanted:
            out.extend(factories[n]())
        return out

    async def _run_one(self, ev: Evaluator, case: EvalCase, mode: str) -> EvalResult:
        started = time.perf_counter()
        with self.tracer.observation(f"eval:{ev.name}", as_type="evaluator", input={"evaluator": ev.name, "method": ev.method}) as span:
            try:
                score, explanation, evidence = await ev.score(case, self.judge)
                score = max(0.0, min(1.0, float(score)))
                result = EvalResult(
                    evaluator=ev.name,
                    method=ev.method,
                    score=score,
                    passed=ev.passed(score),
                    threshold=ev.threshold,
                    higher_is_better=ev.higher_is_better,
                    explanation=explanation,
                    evidence=evidence,
                )
            except Exception as exc:  # evaluator bugs and judge failures alike
                log.warning("evaluator_failed", evaluator=ev.name, error=repr(exc))
                result = EvalResult(
                    evaluator=ev.name,
                    method=ev.method,
                    score=None,
                    passed=None,
                    threshold=ev.threshold,
                    higher_is_better=ev.higher_is_better,
                    error=str(exc),
                )
            result.duration_s = time.perf_counter() - started
            if ev.method == "llm_judge":
                result.judge_model = getattr(self.judge, "model", None)
                result.judge_prompt_version = JUDGE_PROMPT_VERSION
            span.update(
                output=result.model_dump(include={"score", "passed", "explanation", "error"}),
                level="ERROR" if result.error else None,
                metadata={"judge_model": result.judge_model, "threshold": result.threshold},
            )

        m.EVAL_DURATION.labels(ev.name, ev.method).observe(result.duration_s)
        outcome = "error" if result.error else ("pass" if result.passed else "fail")
        m.EVAL_RESULTS.labels(ev.name, mode, outcome).inc()
        if result.score is not None:
            m.EVAL_SCORE.labels(ev.name).observe(result.score)
        return result

    async def evaluate(self, case: EvalCase, names: Iterable[str] | None = None, *, mode: str = "offline") -> list[EvalResult]:
        evaluators = [ev for ev in self.build(names) if ev.applicable(case)]
        # Labelled and judge versions share a name; keep only the first applicable one.
        seen: set[str] = set()
        unique = []
        for ev in evaluators:
            if ev.name not in seen:
                seen.add(ev.name)
                unique.append(ev)
        # Faithfulness and hallucination share one claim analysis: run them in order so
        # the second hits the cache; everything else runs concurrently.
        claim_based = [ev for ev in unique if ev.name in ("faithfulness", "hallucination")]
        others = [ev for ev in unique if ev not in claim_based]

        async def run_claims() -> list[EvalResult]:
            return [await self._run_one(ev, case, mode) for ev in claim_based]

        grouped = await asyncio.gather(run_claims(), *(self._run_one(ev, case, mode) for ev in others))
        results: list[EvalResult] = list(grouped[0]) + list(grouped[1:])
        order = {n: i for i, n in enumerate(ALL_EVALUATORS)}
        return sorted(results, key=lambda r: order.get(r.evaluator, 99))
