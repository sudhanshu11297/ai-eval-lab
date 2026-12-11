"""
Offline evaluation runner + aggregates + regression testing (Phase 6).

Offline evaluation = run a FIXED dataset through the system before shipping a
change (new model, new prompt), score every answer, and compare aggregates with
a baseline. It answers "is this change better or worse?" with numbers.

Flow for one run:
  for each model:
      for each test case (concurrency-limited):
          generate answer   (same question, same prompt version, temperature 0)
          run evaluators    (deterministic + LLM judge)
          store everything  (SQLite, and Langfuse dataset run if configured)
  aggregate per model -> summary (avg scores, pass rates, P95 latency, errors...)

With Langfuse configured, each model's pass is executed through Langfuse's
experiment runner (dataset.run_experiment), so it shows up as a *dataset run*
you can compare side by side in the Langfuse UI. Without Langfuse, the same
task and evaluator functions run locally. The results are identical either way.
"""

from __future__ import annotations

import asyncio
import math
import statistics
import time
from typing import Any

from ..config import Settings
from ..evaluation.base import EvalCase
from ..evaluation.engine import ALL_EVALUATORS, EvaluationEngine, GatewayJudge
from ..logging_config import get_logger
from ..models.base import ChatMessage, GenerationParams, ModelAdapter
from ..models.gateway import ModelGateway
from ..observability.tracing import Tracer
from ..prompts import PromptManager
from ..storage import Store, now_iso
from .common import record_evals, record_interaction
from .datasets import load_dataset, sync_dataset_to_langfuse

log = get_logger(__name__)

# Context precision/recall need RETRIEVED context; the QA set has curated reference
# context, so they are measured in the RAG evaluation (Phase 10) instead.
DEFAULT_OFFLINE_EVALUATORS = [n for n in ALL_EVALUATORS if n not in ("context_precision", "context_recall", "context_retention")]

QUALITY_METRICS = ["correctness", "correctness_llm", "faithfulness", "relevance", "response_quality", "context_precision", "context_recall"]


def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile: the value below which p% of observations fall."""
    if not values:
        return None
    s = sorted(values)
    k = max(0, math.ceil(p / 100 * len(s)) - 1)
    return s[k]


def case_from_dataset(case: dict[str, Any], answer: str) -> EvalCase:
    return EvalCase(
        case_id=case["id"],
        question=case["question"],
        answer=answer,
        expected_answer=case.get("expected_answer"),
        key_facts=case.get("key_facts", []),
        context=case.get("reference_context", []),
        expected_behavior=case.get("expected_behavior"),
        canary=case.get("canary"),
        category=case.get("category"),
        difficulty=case.get("difficulty"),
    )


class OfflineRunner:
    def __init__(self, settings: Settings, adapter: ModelAdapter, gateway: ModelGateway, engine: EvaluationEngine, tracer: Tracer, prompts: PromptManager, store: Store) -> None:
        self.s = settings
        self.adapter = adapter
        self.gateway = gateway
        self.engine = engine
        self.tracer = tracer
        self.prompts = prompts
        self.store = store
        self._tasks: dict[str, asyncio.Task] = {}

    # ----- public API -------------------------------------------------------------
    async def start(
        self,
        dataset: str,
        models: list[str],
        *,
        prompt_version: int | None = None,
        evaluators: list[str] | None = None,
        limit: int | None = None,
        name: str | None = None,
        concurrency: int = 2,
    ) -> str:
        prompt = self.prompts.get("qa-system", prompt_version)
        run_id = await self.store.insert(
            "eval_runs",
            {
                "name": name or f"{dataset} | {prompt.label}",
                "kind": "offline",
                "dataset": dataset,
                "models": models,
                "prompt_version": prompt.label,
                "status": "running",
                "progress": {"done": 0, "total": 0},
                "config": {"evaluators": evaluators or DEFAULT_OFFLINE_EVALUATORS, "limit": limit, "judge_model": self.s.evaluator_model, "temperature": 0},
            },
        )
        task = asyncio.create_task(self._execute(run_id, dataset, models, prompt_version, evaluators, limit, concurrency))
        self._tasks[run_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(run_id, None))
        return run_id

    async def run_blocking(self, *args: Any, **kwargs: Any) -> str:
        """For CLI scripts: start and wait for completion."""
        run_id = await self.start(*args, **kwargs)
        if run_id in self._tasks:
            await self._tasks[run_id]
        return run_id

    # ----- execution ----------------------------------------------------------------
    async def _execute(self, run_id: str, dataset: str, models: list[str], prompt_version: int | None, evaluators: list[str] | None, limit: int | None, concurrency: int) -> None:
        started = time.perf_counter()
        try:
            cases = load_dataset(dataset)["cases"][: limit or None]
            total = len(cases) * len(models)
            progress = {"done": 0, "total": total}
            await self.store.update("eval_runs", run_id, {"progress": progress})

            lf_dataset = None
            if self.tracer.enabled:
                try:
                    lf_dataset = await asyncio.to_thread(sync_dataset_to_langfuse, self.tracer.client, dataset)
                except Exception as exc:
                    log.warning("langfuse_dataset_sync_failed", error=repr(exc))

            for model in models:
                if lf_dataset is not None:
                    await self._run_model_langfuse(run_id, dataset, lf_dataset, model, cases, prompt_version, evaluators, concurrency, progress, bool(limit))
                else:
                    await self._run_model_local(run_id, dataset, model, cases, prompt_version, evaluators, concurrency, progress)

            summary = await self.summarize(run_id)
            summary["wall_clock_s"] = round(time.perf_counter() - started, 1)
            await self.store.update("eval_runs", run_id, {"status": "completed", "finished_at": now_iso(), "summary": summary})
            log.info("offline_run_completed", run_id=run_id, seconds=summary["wall_clock_s"])
        except Exception as exc:
            log.error("offline_run_failed", run_id=run_id, error=repr(exc))
            await self.store.update("eval_runs", run_id, {"status": "failed", "error": repr(exc), "finished_at": now_iso()})
        finally:
            self.tracer.flush()

    def _pipeline(self, gateway: ModelGateway, prompt_version: int | None, evaluators: list[str] | None):
        """Build task + evaluator functions bound to one gateway. Separate gateways
        are needed when running inside Langfuse's experiment thread (own event loop)."""
        engine = EvaluationEngine(GatewayJudge(gateway, self.s.evaluator_model), self.s.eval_thresholds, self.tracer)
        prompt = self.prompts.get("qa-system", prompt_version)
        params = GenerationParams(temperature=0.0, seed=self.s.default_seed, max_tokens=self.s.max_output_tokens)

        async def task(case: dict[str, Any], model: str, run_id: str, trace_id: str | None) -> dict[str, Any]:
            system = prompt.compile(context="\n\n".join(case.get("reference_context", [])))
            messages = [ChatMessage(role="system", content=system), ChatMessage(role="user", content=case["question"])]
            outcome = await gateway.call(model, messages, params, purpose="answer", prompt=prompt.langfuse_prompt, metadata={"case_id": case["id"]})
            trace_id = trace_id or outcome.trace_id
            interaction_id = await record_interaction(
                self.store,
                outcome,
                source="offline",
                question=case["question"],
                trace_id=trace_id,
                prompt_name=prompt.name,
                prompt_version=prompt.label,
                run_id=run_id,
                context=case.get("reference_context", []),
                metadata={"case_id": case["id"], "category": case.get("category"), "difficulty": case.get("difficulty")},
            )
            return {
                "answer": outcome.result.text if outcome.result else "",
                "error": outcome.error,
                "interaction_id": interaction_id,
                "trace_id": trace_id,
                "observation_id": outcome.observation_id,
            }

        async def evaluate(case: dict[str, Any], output: dict[str, Any], model: str, run_id: str, push: bool) -> list:
            if output.get("error"):
                return []  # generation failed: counted in error rate, not scored
            ec = case_from_dataset(case, output["answer"])
            results = await engine.evaluate(ec, evaluators or DEFAULT_OFFLINE_EVALUATORS, mode="offline")
            await record_evals(
                self.store, self.tracer, results, mode="offline", interaction_id=output["interaction_id"],
                trace_id=output["trace_id"], observation_id=output["observation_id"], model=model, run_id=run_id,
                case_id=case["id"], push_scores=push,
            )
            return results

        return task, evaluate, prompt

    async def _run_model_local(self, run_id, dataset, model, cases, prompt_version, evaluators, concurrency, progress) -> None:
        task, evaluate, prompt = self._pipeline(self.gateway, prompt_version, evaluators)
        sem = asyncio.Semaphore(concurrency)

        async def one(case: dict[str, Any]) -> None:
            async with sem:
                with self.tracer.trace(
                    "offline-eval",
                    input={"question": case["question"]},
                    session_id=f"run-{run_id[:8]}",
                    user_id="eval-runner",
                    tags=["offline", dataset, model],
                    metadata={"run_id": run_id, "case_id": case["id"], "prompt": prompt.label},
                ) as root:
                    out = await task(case, model, run_id, root.trace_id)
                    await evaluate(case, out, model, run_id, push=True)
                    root.update(output=out["answer"] or out["error"])
                progress["done"] += 1
                await self.store.update("eval_runs", run_id, {"progress": progress})

        await asyncio.gather(*(one(c) for c in cases))

    async def _run_model_langfuse(self, run_id, dataset, lf_dataset, model, cases, prompt_version, evaluators, concurrency, progress, limited) -> None:
        from langfuse import Evaluation

        by_id = {c["id"]: c for c in cases}
        store = self.store

        def run_in_thread() -> None:
            # Runs in a worker thread with its OWN event loop (Langfuse's runner
            # creates it), so it gets its own gateway/semaphore.
            gateway = ModelGateway(self.adapter, self.tracer, self.s.pricing_file, max_concurrency=concurrency)
            task, evaluate, prompt = self._pipeline(gateway, prompt_version, evaluators)

            async def lf_task(*, item: Any, **_: Any) -> dict[str, Any]:
                case = by_id[item.id.split(":", 1)[1]]
                trace_id = self.tracer.client.get_current_trace_id()  # type: ignore[union-attr]
                out = await task(case, model, run_id, trace_id)
                out["case_id"] = case["id"]
                return out

            async def lf_eval(*, input: Any, output: Any, expected_output: Any, metadata: Any, **_: Any) -> list[Evaluation]:
                case = by_id[output["case_id"]]
                results = await evaluate(case, output, model, run_id, push=False)
                progress["done"] += 1
                store.update_sync("eval_runs", run_id, {"progress": progress})
                return [
                    Evaluation(
                        name=r.evaluator,
                        value=round(r.score, 4),
                        comment=(r.explanation or "")[:500],
                        metadata={"method": r.method, "passed": r.passed, "threshold": r.threshold},
                    )
                    for r in results
                    if r.score is not None
                ]

            # Only the items in this run (all of them unless a limit was given).
            items = [it for it in lf_dataset.items if it.id.split(":", 1)[1] in by_id] if limited else None
            kwargs: dict[str, Any] = dict(
                name=dataset,
                run_name=f"{model} | {prompt.label} | {run_id[:8]}",
                description=f"Offline run {run_id}",
                task=lf_task,
                evaluators=[lf_eval],
                max_concurrency=concurrency,
                metadata={"model": model, "prompt": prompt.label, "run_id": run_id, "judge": self.s.evaluator_model},
            )
            if items is not None:
                self.tracer.client.run_experiment(data=items, **kwargs)  # type: ignore[union-attr]
            else:
                lf_dataset.run_experiment(**kwargs)

        await asyncio.to_thread(run_in_thread)

    # ----- aggregates -----------------------------------------------------------------
    async def summarize(self, run_id: str) -> dict[str, Any]:
        inter = await self.store.query("SELECT * FROM interactions WHERE run_id = ?", (run_id,))
        evals = await self.store.query("SELECT * FROM eval_results WHERE run_id = ?", (run_id,))
        return aggregate(inter, evals)

    async def compare(self, baseline_id: str, candidate_id: str, tolerances: dict[str, float] | None = None) -> dict[str, Any]:
        runs = {r["id"]: r for r in await self.store.query("SELECT * FROM eval_runs WHERE id IN (?, ?)", (baseline_id, candidate_id))}
        if baseline_id not in runs or candidate_id not in runs:
            raise KeyError("run not found")
        base_evals = await self.store.query("SELECT * FROM eval_results WHERE run_id = ?", (baseline_id,))
        cand_evals = await self.store.query("SELECT * FROM eval_results WHERE run_id = ?", (candidate_id,))
        return regression_report(runs[baseline_id], runs[candidate_id], base_evals, cand_evals, tolerances)


def aggregate(interactions: list[dict[str, Any]], evals: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-model aggregate metrics. Every number is computed from stored rows."""
    models = sorted({i["model"] for i in interactions})
    per_model: dict[str, Any] = {}
    for model in models:
        rows = [i for i in interactions if i["model"] == model]
        ok = [r for r in rows if r["status"] == "success"]
        lat = [r["latency_s"] for r in ok if r["latency_s"] is not None]
        mev = [e for e in evals if e["model"] == model]
        evaluators: dict[str, Any] = {}
        for name in sorted({e["evaluator"] for e in mev}):
            es = [e for e in mev if e["evaluator"] == name]
            scored = [e["score"] for e in es if e["score"] is not None]
            judged = [e for e in es if e["passed"] is not None]
            evaluators[name] = {
                "avg_score": round(statistics.fmean(scored), 4) if scored else None,
                "pass_rate": round(sum(e["passed"] for e in judged) / len(judged), 4) if judged else None,
                "n": len(es),
                "errors": sum(1 for e in es if e["error"]),
                "method": es[0]["method"],
            }
        hall = [e for e in mev if e["evaluator"] == "hallucination" and e["score"] is not None]
        costs = [r["cost_usd"] for r in ok if r["cost_usd"] is not None]
        per_model[model] = {
            "requests": len(rows),
            "errors": len(rows) - len(ok),
            "error_rate": round((len(rows) - len(ok)) / len(rows), 4) if rows else None,
            "avg_latency_s": round(statistics.fmean(lat), 3) if lat else None,
            "p50_latency_s": round(percentile(lat, 50), 3) if lat else None,
            "p95_latency_s": round(percentile(lat, 95), 3) if lat else None,
            "p99_latency_s": round(percentile(lat, 99), 3) if lat else None,
            "input_tokens": sum(r["input_tokens"] or 0 for r in ok),
            "output_tokens": sum(r["output_tokens"] or 0 for r in ok),
            "total_tokens": sum(r["total_tokens"] or 0 for r in ok),
            "avg_tokens_per_request": round(statistics.fmean([r["total_tokens"] for r in ok]), 1) if ok else None,
            "estimated_cost_usd": round(sum(costs), 6) if costs else None,
            # Share of answers with at least one unsupported claim.
            "hallucination_rate": round(sum(1 for e in hall if e["score"] > 0) / len(hall), 4) if hall else None,
            "evaluators": evaluators,
        }
    return {"models": per_model}


def regression_report(baseline: dict[str, Any], candidate: dict[str, Any], base_evals: list[dict], cand_evals: list[dict], tolerances: dict[str, float] | None = None) -> dict[str, Any]:
    """Compare candidate vs baseline per model.

    Rules (all configurable):
      quality score   regresses if it drops by more than `score_drop` (absolute)
      hallucination   regresses if the rate rises by more than `hallucination_rise`
      error rate      regresses if it rises by more than `error_rate_rise`
      P95 latency     regresses if it grows by more than `latency_increase` (relative)
    Also lists individual cases that PASSED in the baseline and FAIL now ("flips"):
    aggregate averages can hide a few badly broken cases.
    """
    tol = {"score_drop": 0.05, "hallucination_rise": 0.05, "error_rate_rise": 0.02, "latency_increase": 0.25, **(tolerances or {})}
    bsum = (baseline.get("summary") or {}).get("models", {})
    csum = (candidate.get("summary") or {}).get("models", {})
    checks: list[dict[str, Any]] = []
    for model in sorted(set(bsum) & set(csum)):
        b, c = bsum[model], csum[model]
        for metric in QUALITY_METRICS:
            bv = (b["evaluators"].get(metric) or {}).get("avg_score")
            cv = (c["evaluators"].get(metric) or {}).get("avg_score")
            if bv is None or cv is None:
                continue
            checks.append({"model": model, "metric": metric, "baseline": bv, "candidate": cv, "delta": round(cv - bv, 4), "regressed": cv < bv - tol["score_drop"]})
        for metric, key, rule in (
            ("hallucination_rate", "hallucination_rise", lambda bv, cv: cv > bv + tol["hallucination_rise"]),
            ("error_rate", "error_rate_rise", lambda bv, cv: cv > bv + tol["error_rate_rise"]),
            ("p95_latency_s", "latency_increase", lambda bv, cv: cv > bv * (1 + tol["latency_increase"])),
        ):
            bv, cv = b.get(metric), c.get(metric)
            if bv is None or cv is None:
                continue
            checks.append({"model": model, "metric": metric, "baseline": bv, "candidate": cv, "delta": round(cv - bv, 4), "regressed": bool(rule(bv, cv))})

    def passed_map(evals: list[dict]) -> dict[tuple, int]:
        return {(e["model"], e["case_id"], e["evaluator"]): e["passed"] for e in evals if e["passed"] is not None}

    bp, cp = passed_map(base_evals), passed_map(cand_evals)
    flips = [{"model": k[0], "case_id": k[1], "evaluator": k[2]} for k, v in bp.items() if v == 1 and cp.get(k) == 0]
    regressions = [c for c in checks if c["regressed"]]
    return {
        "baseline": {"id": baseline["id"], "name": baseline["name"], "prompt_version": baseline["prompt_version"]},
        "candidate": {"id": candidate["id"], "name": candidate["name"], "prompt_version": candidate["prompt_version"]},
        "tolerances": tol,
        "verdict": "FAIL" if regressions else "PASS",
        "regressions": regressions,
        "checks": checks,
        "case_flips": flips,
    }
