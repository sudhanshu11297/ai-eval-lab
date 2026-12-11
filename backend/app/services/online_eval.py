"""
Online evaluation (Phase 7): evaluating LIVE traffic, after the fact.

Request path (what the user waits for):
    question -> models -> cheap synchronous checks -> response returned
Background path (what the user does NOT wait for):
    queue -> LLM judges -> scores attached to the SAME Langfuse trace -> metrics

Why asynchronous: a 4B judge needs several seconds per evaluator. Doing that
before responding would multiply the user's latency for no benefit to them.

Production patterns shown here:
  * Sampling (ONLINE_EVAL_SAMPLE_RATE): judge only a fraction of traffic to cap cost.
  * Bounded queue with load shedding: when the judge can't keep up, new jobs are
    DROPPED and counted (online_eval_dropped_total) instead of letting memory
    grow without limit or slowing down user requests.
  * Scores are attached to the original trace via trace_id, so in Langfuse
    the answer and its later evaluation appear together.
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass

from ..evaluation.base import EvalCase
from ..evaluation.engine import EvaluationEngine
from ..logging_config import get_logger
from ..observability import metrics as m
from ..observability.tracing import Tracer
from ..storage import Store
from .common import record_evals

log = get_logger(__name__)


@dataclass
class OnlineJob:
    interaction_id: str
    trace_id: str
    parent_observation_id: str | None  # the model's span: evaluation nests under it
    generation_id: str | None  # scores attach to the generation
    model: str
    case: EvalCase


class OnlineEvaluator:
    def __init__(self, engine: EvaluationEngine, store: Store, tracer: Tracer, *, sample_rate: float, workers: int, queue_size: int) -> None:
        self.engine = engine
        self.store = store
        self.tracer = tracer
        self.sample_rate = sample_rate
        self.n_workers = workers
        self.queue: asyncio.Queue[OnlineJob] = asyncio.Queue(maxsize=queue_size)
        self._tasks: list[asyncio.Task] = []
        self.processed = 0

    def start(self) -> None:
        self._tasks = [asyncio.create_task(self._worker(i), name=f"online-eval-{i}") for i in range(self.n_workers)]

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    def submit(self, job: OnlineJob) -> str:
        """Returns 'queued', 'sampled_out' or 'dropped'. Never blocks the caller."""
        if random.random() >= self.sample_rate:
            return "sampled_out"
        try:
            self.queue.put_nowait(job)
        except asyncio.QueueFull:
            m.ONLINE_EVAL_DROPPED.inc()
            log.warning("online_eval_dropped", trace_id=job.trace_id, queue_size=self.queue.maxsize)
            return "dropped"
        m.ONLINE_EVAL_QUEUE.set(self.queue.qsize())
        return "queued"

    def evaluator_names(self, case: EvalCase) -> list[str]:
        names = ["relevance", "response_quality"]
        if case.context:
            names += ["faithfulness", "hallucination"]
        if case.expected_answer or case.key_facts:
            names += ["correctness", "correctness_llm"]
        if case.history and case.must_remember:
            names.append("context_retention")
        return names

    async def _worker(self, idx: int) -> None:
        while True:
            job = await self.queue.get()
            m.ONLINE_EVAL_QUEUE.set(self.queue.qsize())
            try:
                with self.tracer.attach(job.trace_id, job.parent_observation_id, "online-evaluation", as_type="span", input={"model": job.model}):
                    results = await self.engine.evaluate(job.case, self.evaluator_names(job.case), mode="online")
                await record_evals(
                    self.store,
                    self.tracer,
                    results,
                    mode="online",
                    interaction_id=job.interaction_id,
                    trace_id=job.trace_id,
                    observation_id=job.generation_id,
                    model=job.model,
                )
                self.processed += 1
                log.info("online_eval_done", trace_id=job.trace_id, model=job.model, evaluators=[r.evaluator for r in results])
            except Exception as exc:  # a bad job must not kill the worker
                log.error("online_eval_failed", trace_id=job.trace_id, error=repr(exc))
            finally:
                self.queue.task_done()
