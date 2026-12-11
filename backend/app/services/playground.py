"""
Multi-model playground (Phases 2-4, 7).

One user question -> one Langfuse trace:

  trace "playground"  (session_id, user_id, tags, prompt version)
   ├─ span "model:qwen2.5:3b"
   │   ├─ generation "answer:qwen2.5:3b"     (input, output, tokens, cost, latency)
   │   ├─ evaluator "eval:non_empty"          (synchronous, deterministic)
   │   └─ span "online-evaluation"            (added LATER by the background worker)
   │        └─ evaluator "eval:relevance" ... (LLM judge)
   ├─ span "model:llama3.2:3b" ...
   └─ span "model:mistral:7b" ...

The three models run concurrently (asyncio.gather), so total latency is roughly
the slowest model, not the sum (bounded by MAX_CONCURRENT_MODEL_CALLS).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from ..config import Settings
from ..evaluation.base import EvalCase
from ..evaluation.engine import SYNC_EVALUATORS, EvaluationEngine
from ..models.base import ChatMessage, GenerationParams
from ..models.gateway import ModelGateway
from ..observability.tracing import Tracer
from ..prompts import PromptManager
from ..storage import Store
from .common import record_evals, record_interaction
from .online_eval import OnlineEvaluator, OnlineJob


class PlaygroundService:
    def __init__(self, settings: Settings, gateway: ModelGateway, tracer: Tracer, prompts: PromptManager, engine: EvaluationEngine, online: OnlineEvaluator, store: Store) -> None:
        self.s = settings
        self.gateway = gateway
        self.tracer = tracer
        self.prompts = prompts
        self.engine = engine
        self.online = online
        self.store = store

    async def ask(
        self,
        question: str,
        models: list[str],
        *,
        mode: str = "all",
        session_id: str | None = None,
        user_id: str | None = None,
        context: list[str] | None = None,
        expected_answer: str | None = None,
        prompt_version: int | None = None,
        online_eval: bool = True,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        session_id = session_id or f"sess-{uuid.uuid4().hex[:12]}"
        user_id = user_id or "user-demo-001"  # synthetic IDs only, never real personal data
        prompt = self.prompts.get("qa-system", prompt_version)
        system = prompt.compile(context="\n\n".join(context or []))
        messages = [ChatMessage(role="system", content=system), ChatMessage(role="user", content=question)]
        params = GenerationParams(
            temperature=self.s.default_temperature if temperature is None else temperature,
            seed=self.s.default_seed,
            max_tokens=self.s.max_output_tokens,
        )

        with self.tracer.trace(
            "playground",
            input={"question": question, "models": models, "context": context or []},
            session_id=session_id,
            user_id=user_id,
            tags=["playground", f"mode:{mode}"],
            metadata={"prompt": prompt.label, "prompt_source": prompt.source},
            version=prompt.label,
        ) as root:
            trace_id = root.trace_id

            async def run_model(model: str) -> dict[str, Any]:
                with self.tracer.observation(f"model:{model}", as_type="span", input={"question": question}) as model_span:
                    outcome = await self.gateway.call(model, messages, params, purpose="answer", prompt=prompt.langfuse_prompt)
                    interaction_id = await record_interaction(
                        self.store,
                        outcome,
                        source="playground",
                        question=question,
                        trace_id=trace_id,
                        session_id=session_id,
                        user_id=user_id,
                        prompt_name=prompt.name,
                        prompt_version=prompt.label,
                        context=context,
                        metadata={"mode": mode},
                    )
                    item: dict[str, Any] = {
                        "interaction_id": interaction_id,
                        "model": model,
                        "model_digest": outcome.result.model_digest if outcome.result else None,
                        "response": outcome.result.text if outcome.result else None,
                        "status": "success" if outcome.ok else "error",
                        "error": outcome.error,
                        "error_reason": outcome.error_reason,
                        "latency_s": round(outcome.latency_s, 3),
                        "input_tokens": outcome.result.input_tokens if outcome.result else 0,
                        "output_tokens": outcome.result.output_tokens if outcome.result else 0,
                        "total_tokens": outcome.result.total_tokens if outcome.result else 0,
                        "tokens_per_second": round(outcome.result.tokens_per_second, 2) if outcome.result else None,
                        "finish_reason": outcome.result.finish_reason if outcome.result else None,
                        "cost_usd": outcome.cost_usd,
                        "sync_evaluations": [],
                        "online_evaluation": "skipped",
                    }
                    if not outcome.ok:
                        model_span.update(level="ERROR", status_message=outcome.error)
                        return item

                    case = EvalCase(question=question, answer=outcome.result.text, context=context or [], expected_answer=expected_answer, expected_behavior="answer")  # type: ignore[union-attr]
                    # SYNCHRONOUS evaluation: deterministic, milliseconds, safe to do inline.
                    sync_results = await self.engine.evaluate(case, SYNC_EVALUATORS, mode="online")
                    await record_evals(self.store, self.tracer, sync_results, mode="online", interaction_id=interaction_id, trace_id=trace_id, observation_id=outcome.observation_id, model=model)
                    item["sync_evaluations"] = [r.model_dump(include={"evaluator", "method", "score", "passed", "explanation"}) for r in sync_results]
                    model_span.update(output=outcome.result.text)  # type: ignore[union-attr]
                    # ASYNCHRONOUS evaluation: hand off to the background queue and return.
                    if online_eval and self.s.online_eval_enabled:
                        item["online_evaluation"] = self.online.submit(
                            OnlineJob(interaction_id, trace_id, getattr(model_span, "id", None), outcome.observation_id, model, case)
                        )
                    return item

            results = await asyncio.gather(*(run_model(mdl) for mdl in models))
            root.update(output={r["model"]: r["response"] or f"ERROR: {r['error']}" for r in results})

        return {
            "trace_id": trace_id,
            "trace_url": self.tracer.trace_url(trace_id),
            "session_id": session_id,
            "user_id": user_id,
            "prompt_version": prompt.label,
            "mode": mode,
            "results": results,
        }
