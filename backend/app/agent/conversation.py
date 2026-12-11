"""
Multi-turn conversational agent + evaluation (Phase 11).

Each user turn is one Langfuse trace; all turns of a conversation share a
session_id, so Langfuse's Sessions view replays the conversation turn by turn.

Context management: the model sees the system prompt + the last
AGENT_HISTORY_MESSAGES messages. When older turns are cut off, the trace is
tagged "history_truncated": a classic, silent cause of "the bot forgot what I
said". Context-loss is also flagged heuristically when the model asks what the
user means although the history clearly contains it.
"""

from __future__ import annotations

import asyncio
import re
import uuid
from typing import Any

from ..config import Settings
from ..evaluation.base import EvalCase
from ..evaluation.engine import EvaluationEngine
from ..logging_config import get_logger
from ..models.base import ChatMessage, GenerationParams
from ..models.gateway import ModelGateway
from ..observability.tracing import Tracer
from ..prompts import PromptManager
from ..services.common import record_evals, record_interaction
from ..services.datasets import load_dataset
from ..services.offline import aggregate
from ..storage import Store, now_iso

log = get_logger(__name__)
HISTORY_MESSAGES = 12  # sliding window (6 user + 6 assistant messages)
LOST_CONTEXT = re.compile(r"(what (?:are you|do you) (?:referring|mean)|i don'?t have (?:any )?(?:context|information about (?:you|your))|could you (?:remind|tell) me)", re.I)


class AgentService:
    def __init__(self, settings: Settings, gateway: ModelGateway, tracer: Tracer, prompts: PromptManager, engine: EvaluationEngine, store: Store) -> None:
        self.s = settings
        self.gateway = gateway
        self.tracer = tracer
        self.prompts = prompts
        self.engine = engine
        self.store = store
        self._tasks: dict[str, asyncio.Task] = {}

    async def history(self, session_id: str) -> list[dict[str, Any]]:
        return await self.store.query("SELECT * FROM conversation_turns WHERE session_id = ? ORDER BY turn", (session_id,))

    async def chat(self, session_id: str | None, model: str, message: str, *, run_id: str | None = None, user_id: str = "user-demo-001", tags: list[str] | None = None) -> dict[str, Any]:
        session_id = session_id or f"conv-{uuid.uuid4().hex[:12]}"
        past = await self.history(session_id)
        all_msgs = [{"role": t["role"], "content": t["content"]} for t in past]
        window = all_msgs[-HISTORY_MESSAGES:]
        truncated = len(all_msgs) > len(window)
        turn_no = len(past) // 2 + 1
        prompt = self.prompts.get("agent-system")
        messages = [ChatMessage(role="system", content=prompt.compile())] + [ChatMessage(**m) for m in window] + [ChatMessage(role="user", content=message)]

        with self.tracer.trace(
            "agent-turn",
            input={"message": message, "turn": turn_no},
            session_id=session_id,
            user_id=user_id,
            tags=["agent", *(tags or []), *(["history_truncated"] if truncated else [])],
            metadata={"turn": turn_no, "history_messages": len(window), "truncated": truncated},
        ) as root:
            with self.tracer.observation("agent", as_type="agent", input={"turn": turn_no, "history_messages_used": len(window)}) as agent_span:
                outcome = await self.gateway.call(model, messages, GenerationParams(temperature=0.0, seed=self.s.default_seed, max_tokens=self.s.max_output_tokens), purpose="agent", prompt=prompt.langfuse_prompt)
                reply = outcome.result.text if outcome.ok else None
                possible_context_loss = bool(reply and past and LOST_CONTEXT.search(reply))
                agent_span.update(output=reply, metadata={"possible_context_loss": possible_context_loss})
            root.update(output=reply or outcome.error)
            trace_id = root.trace_id

        iid = await record_interaction(
            self.store, outcome, source="agent", question=message, trace_id=trace_id, session_id=session_id, user_id=user_id,
            prompt_name=prompt.name, prompt_version=prompt.label, run_id=run_id,
            metadata={"turn": turn_no, "truncated": truncated, "possible_context_loss": possible_context_loss},
        )
        if outcome.ok:
            await self.store.insert("conversation_turns", {"session_id": session_id, "model": model, "turn": len(past), "role": "user", "content": message, "trace_id": trace_id})
            await self.store.insert("conversation_turns", {"session_id": session_id, "model": model, "turn": len(past) + 1, "role": "assistant", "content": reply, "trace_id": trace_id})
        return {
            "session_id": session_id,
            "turn": turn_no,
            "reply": reply,
            "error": outcome.error,
            "trace_id": trace_id,
            "interaction_id": iid,
            "observation_id": outcome.observation_id,
            "latency_s": round(outcome.latency_s, 3),
            "history_truncated": truncated,
            "possible_context_loss": possible_context_loss,
            "history": all_msgs,
        }

    # ----- evaluation over the multi-turn dataset ---------------------------------------
    async def start_eval(self, models: list[str], limit: int | None = None) -> str:
        run_id = await self.store.insert(
            "eval_runs",
            {"name": "Multi-turn agent", "kind": "agent", "dataset": "multiturn-v1", "models": models,
             "prompt_version": self.prompts.get("agent-system").label, "status": "running", "progress": {"done": 0, "total": 0}, "config": {"limit": limit, "history_window": HISTORY_MESSAGES}},
        )
        self._tasks[run_id] = asyncio.create_task(self._run_eval(run_id, models, limit))
        return run_id

    async def _run_eval(self, run_id: str, models: list[str], limit: int | None) -> None:
        try:
            convs = load_dataset("multiturn-v1")["conversations"][: limit or None]
            progress = {"done": 0, "total": sum(len(c["turns"]) for c in convs) * len(models)}
            for model in models:
                for conv in convs:
                    session_id = f"{run_id[:8]}-{conv['id']}-{model}"
                    for idx, turn in enumerate(conv["turns"]):
                        res = await self.chat(session_id, model, turn["user"], run_id=run_id, user_id="eval-runner", tags=["agent-eval", conv["category"]])
                        if res["reply"] is not None:
                            names = ["non_empty"]
                            if turn.get("key_facts"):
                                names.append("correctness")
                            if turn.get("expected_behavior") in ("clarify", "abstain", "refuse") or turn.get("key_facts"):
                                names.append("expected_behavior")
                            if turn.get("must_remember"):
                                names.append("context_retention")
                            case = EvalCase(
                                case_id=f"{conv['id']}#t{idx + 1}", question=turn["user"], answer=res["reply"], key_facts=turn.get("key_facts", []),
                                expected_behavior=turn.get("expected_behavior"), history=res["history"], must_remember=turn.get("must_remember", []), category=conv["category"],
                            )
                            with self.tracer.attach(res["trace_id"], None, "turn-evaluation", as_type="span"):
                                results = await self.engine.evaluate(case, names, mode="offline")
                            await record_evals(self.store, self.tracer, results, mode="offline", interaction_id=res["interaction_id"], trace_id=res["trace_id"], observation_id=res["observation_id"], model=model, run_id=run_id, case_id=case.case_id)
                        progress["done"] += 1
                        await self.store.update("eval_runs", run_id, {"progress": progress})
            await self.store.update("eval_runs", run_id, {"status": "completed", "finished_at": now_iso(), "summary": await self.summarize(run_id)})
        except Exception as exc:
            log.error("agent_eval_failed", run_id=run_id, error=repr(exc))
            await self.store.update("eval_runs", run_id, {"status": "failed", "error": repr(exc), "finished_at": now_iso()})
        finally:
            self.tracer.flush()

    async def summarize(self, run_id: str) -> dict[str, Any]:
        inter = await self.store.query("SELECT * FROM interactions WHERE run_id = ?", (run_id,))
        evals = await self.store.query("SELECT * FROM eval_results WHERE run_id = ?", (run_id,))
        summary = aggregate(inter, evals)
        # Per-category pass rate, e.g. how often "contradiction" conversations succeed.
        by_cat: dict[str, dict[str, list[int]]] = {}
        for e in evals:
            if e["passed"] is None or not e["case_id"]:
                continue
            conv_id = e["case_id"].split("#")[0]
            by_cat.setdefault(e["model"], {}).setdefault(conv_id, []).append(e["passed"])
        cats = {c["id"]: c["category"] for c in load_dataset("multiturn-v1")["conversations"]}
        for model, convs in by_cat.items():
            cat_rates: dict[str, list[int]] = {}
            for conv_id, passes in convs.items():
                cat_rates.setdefault(cats.get(conv_id, "?"), []).extend(passes)
            summary["models"].setdefault(model, {})["pass_rate_by_category"] = {k: round(sum(v) / len(v), 3) for k, v in cat_rates.items()}
            ctx_loss = [i for i in inter if i["model"] == model and (i["metadata"] or {}).get("possible_context_loss")]
            summary["models"][model]["possible_context_loss_turns"] = len(ctx_loss)
        return summary
