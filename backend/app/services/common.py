"""Helpers shared by the playground, offline runner, RAG and agent services."""

from __future__ import annotations

from typing import Any

from ..evaluation.base import EvalResult
from ..models.gateway import CallOutcome
from ..observability.tracing import Tracer
from ..storage import Store


async def record_interaction(
    store: Store,
    outcome: CallOutcome,
    *,
    source: str,
    question: str,
    trace_id: str | None,
    session_id: str | None = None,
    user_id: str | None = None,
    prompt_name: str | None = None,
    prompt_version: str | None = None,
    run_id: str | None = None,
    context: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> str:
    r = outcome.result
    return await store.insert(
        "interactions",
        {
            "source": source,
            "run_id": run_id,
            "trace_id": trace_id,
            "observation_id": outcome.observation_id,
            "session_id": session_id,
            "user_id": user_id,
            "model": outcome.model,
            "model_digest": r.model_digest if r else None,
            "prompt_name": prompt_name,
            "prompt_version": prompt_version,
            "question": question,
            "context": context or [],
            "response": r.text if r else None,
            "input_tokens": r.input_tokens if r else 0,
            "output_tokens": r.output_tokens if r else 0,
            "total_tokens": r.total_tokens if r else 0,
            "latency_s": outcome.latency_s,
            "tokens_per_second": r.tokens_per_second if r else None,
            "cost_usd": outcome.cost_usd,
            "status": "success" if outcome.ok else "error",
            "error": f"{outcome.error_reason}: {outcome.error}" if outcome.error else None,
            "finish_reason": r.finish_reason if r else None,
            "metadata": metadata or {},
        },
    )


async def record_evals(
    store: Store,
    tracer: Tracer,
    results: list[EvalResult],
    *,
    mode: str,
    interaction_id: str | None,
    trace_id: str | None,
    observation_id: str | None,
    model: str | None,
    run_id: str | None = None,
    case_id: str | None = None,
    push_scores: bool = True,
) -> None:
    """Persist evaluator results locally and attach them to the Langfuse trace as scores.

    Score naming: the evaluator name (e.g. "faithfulness"). The comment holds the
    explanation; metadata says HOW it was produced (deterministic vs llm_judge),
    so nobody mistakes a judge's opinion for a measured fact."""
    for r in results:
        await store.insert(
            "eval_results",
            {
                "interaction_id": interaction_id,
                "trace_id": trace_id,
                "run_id": run_id,
                "case_id": case_id,
                "model": model,
                "evaluator": r.evaluator,
                "method": r.method,
                "mode": mode,
                "score": r.score,
                "passed": None if r.passed is None else int(r.passed),
                "threshold": r.threshold,
                "higher_is_better": int(r.higher_is_better),
                "explanation": r.explanation,
                "evidence": r.evidence,
                "error": r.error,
                "duration_s": r.duration_s,
            },
        )
        if push_scores and trace_id and r.score is not None:
            tracer.score(
                trace_id=trace_id,
                observation_id=observation_id,
                name=r.evaluator,
                value=round(r.score, 4),
                data_type="NUMERIC",
                comment=(r.explanation or "")[:500],
                metadata={
                    "method": r.method,
                    "mode": mode,
                    "passed": r.passed,
                    "threshold": r.threshold,
                    "higher_is_better": r.higher_is_better,
                    "judge_model": r.judge_model,
                    "model": model,
                },
            )
