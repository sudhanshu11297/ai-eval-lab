"""HTTP API (Phases 2-13). Every number returned here comes from real stored data."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from ..models.base import ModelError
from ..models.chaos import Fault
from ..services.datasets import list_datasets
from ..services.offline import aggregate
from ..state import AppState
from .schemas import AgentChatRequest, AgentEvalRequest, AskRequest, ChaosRequest, FeedbackRequest, OfflineRunRequest, RAGEvalRequest, RAGQueryRequest

router = APIRouter()


def st(request: Request) -> AppState:
    return request.app.state.lab


# ----- health & metadata --------------------------------------------------------------
@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    """Liveness + dependency status. Docker's health check calls this.
    The backend reports 'degraded' (still HTTP 200) when Ollama is down, so the
    container isn't restarted for a problem a restart can't fix."""
    s = st(request)
    try:
        ollama = await s.adapter.health()
    except ModelError as exc:
        ollama = {"status": "down", "error": str(exc)}
    return {
        "status": "ok" if ollama.get("status") == "ok" else "degraded",
        "ollama": ollama,
        "langfuse": "enabled" if s.tracer.enabled else "disabled",
        "online_eval_queue": s.online.queue.qsize(),
    }


@router.get("/metrics")
async def metrics() -> Response:
    """Prometheus scrape endpoint (text exposition format)."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.get("/api/models")
async def models(request: Request) -> dict[str, Any]:
    s = st(request)
    try:
        installed = {m["name"]: m for m in await s.adapter.list_models()}
        running = {m["name"]: m for m in await s.adapter.running_models()}
        error = None
    except ModelError as exc:
        installed, running, error = {}, {}, str(exc)

    def info(name: str, role: str) -> dict[str, Any]:
        full = name if ":" in name else f"{name}:latest"
        inst = installed.get(full)
        run = running.get(full)
        return {
            "name": name,
            "role": role,
            "installed": inst is not None,
            "size_gb": round(inst["size"] / 1e9, 2) if inst else None,
            "digest": inst.get("digest", "")[:12] if inst else None,
            "family": (inst.get("details") or {}).get("family") if inst else None,
            "parameter_size": (inst.get("details") or {}).get("parameter_size") if inst else None,
            "quantization": (inst.get("details") or {}).get("quantization_level") if inst else None,
            "loaded": run is not None,
            "gpu_share": round(run["size_vram"] / run["size"], 2) if run and run.get("size") else None,
        }

    cfg = s.settings
    return {
        "candidates": [info(n, "candidate") for n in cfg.candidate_models],
        "evaluator": info(cfg.evaluator_model, "evaluator"),
        "embedding": info(cfg.embedding_model, "embedding"),
        "error": error,
        "thresholds": cfg.eval_thresholds,
        "chaos": {k: v.model_dump() for k, v in s.adapter.faults.items()},
    }


@router.get("/api/observability/links")
async def links(request: Request) -> dict[str, Any]:
    cfg = st(request).settings
    return {
        "langfuse": cfg.langfuse_public_url if st(request).tracer.enabled else None,
        "grafana": cfg.grafana_public_url,
        "grafana_dashboard": f"{cfg.grafana_public_url}/d/llm-lab-overview",
        "prometheus": cfg.prometheus_public_url,
        "prometheus_targets": f"{cfg.prometheus_public_url}/targets",
        "backend_metrics": "/metrics",
        "api_docs": "/docs",
    }


# ----- playground -------------------------------------------------------------------
@router.post("/api/ask")
async def ask(body: AskRequest, request: Request) -> dict[str, Any]:
    s = st(request)
    models = body.models or s.settings.candidate_models
    if body.mode == "single":
        if not body.models or len(body.models) != 1:
            raise HTTPException(422, "mode 'single' needs exactly one model in 'models'")
    result = await s.playground.ask(
        body.question, models, mode=body.mode, session_id=body.session_id, user_id=body.user_id, context=body.context,
        expected_answer=body.expected_answer, prompt_version=body.prompt_version, online_eval=body.online_eval, temperature=body.temperature,
    )
    if result.get("trace_url") is None and s.tracer.enabled:
        result["trace_url"] = await asyncio.to_thread(s.tracer.trace_url, result["trace_id"])
    return result


@router.get("/api/interactions")
async def interactions(request: Request, source: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    sql = "SELECT * FROM interactions" + (" WHERE source = ?" if source else "") + " ORDER BY created_at DESC LIMIT ?"
    return await st(request).store.query(sql, (source, limit) if source else (limit,))


@router.get("/api/interactions/{interaction_id}")
async def interaction(interaction_id: str, request: Request) -> dict[str, Any]:
    s = st(request)
    rows = await s.store.query("SELECT * FROM interactions WHERE id = ?", (interaction_id,))
    if not rows:
        raise HTTPException(404, "interaction not found")
    evals = await s.store.query("SELECT * FROM eval_results WHERE interaction_id = ? ORDER BY created_at", (interaction_id,))
    feedback = await s.store.query("SELECT * FROM feedback WHERE interaction_id = ?", (interaction_id,))
    return {**rows[0], "evaluations": evals, "feedback": feedback}


@router.post("/api/feedback")
async def feedback(body: FeedbackRequest, request: Request) -> dict[str, Any]:
    """Human feedback = the 'human' evaluation method. Sent to Langfuse as a BOOLEAN
    score named user_feedback on the same trace as the automated scores."""
    s = st(request)
    fid = await s.store.insert("feedback", body.model_dump())
    await asyncio.to_thread(
        s.tracer.score, trace_id=body.trace_id, name="user_feedback", value=float(body.value), data_type="BOOLEAN",
        comment=body.comment, metadata={"method": "human", "interaction_id": body.interaction_id},
    )
    return {"id": fid, "status": "recorded"}


# ----- overview stats (live traffic) -------------------------------------------------
@router.get("/api/stats/overview")
async def overview(request: Request, window_minutes: int = 60, sources: str = "playground,rag,agent") -> dict[str, Any]:
    s = st(request)
    since = (datetime.now(UTC) - timedelta(minutes=window_minutes)).isoformat()
    src = [x for x in sources.split(",") if x]
    marks = ",".join("?" for _ in src)
    inter = await s.store.query(f"SELECT * FROM interactions WHERE created_at >= ? AND source IN ({marks})", (since, *src))
    evals = await s.store.query(f"SELECT * FROM eval_results WHERE created_at >= ? AND mode = 'online'", (since,))
    summary = aggregate(inter, evals)
    series = await s.store.query(
        f"SELECT substr(created_at, 1, 16) AS minute, model, COUNT(*) AS requests, AVG(latency_s) AS avg_latency_s, "
        f"SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS errors, SUM(total_tokens) AS tokens "
        f"FROM interactions WHERE created_at >= ? AND source IN ({marks}) GROUP BY minute, model ORDER BY minute",
        (since, *src),
    )
    recent_errors = [
        {k: i[k] for k in ("created_at", "model", "source", "error", "trace_id")} for i in sorted(inter, key=lambda r: r["created_at"], reverse=True) if i["status"] == "error"
    ][:10]
    fb = await s.store.query("SELECT value FROM feedback WHERE created_at >= ?", (since,))
    try:
        health_info = await s.adapter.health()
    except ModelError as exc:
        health_info = {"status": "down", "error": str(exc)}
    return {
        "window_minutes": window_minutes,
        "total_requests": len(inter),
        "total_errors": sum(1 for i in inter if i["status"] == "error"),
        "models": summary["models"],
        "timeseries": series,
        "recent_errors": recent_errors,
        "online_eval": {"queue_depth": s.online.queue.qsize(), "processed": s.online.processed},
        "human_feedback": {"count": len(fb), "positive_rate": round(sum(f["value"] for f in fb) / len(fb), 3) if fb else None},
        "ollama": health_info,
        "langfuse": "enabled" if s.tracer.enabled else "disabled",
    }


# ----- offline evaluation -------------------------------------------------------------
@router.get("/api/datasets")
async def datasets() -> list[dict[str, Any]]:
    return list_datasets()


@router.post("/api/evaluations/runs")
async def start_run(body: OfflineRunRequest, request: Request) -> dict[str, Any]:
    s = st(request)
    models = body.models or s.settings.candidate_models
    try:
        run_id = await s.offline.start(body.dataset, models, prompt_version=body.prompt_version, evaluators=body.evaluators, limit=body.limit, name=body.name, concurrency=body.concurrency)
    except KeyError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"run_id": run_id, "status": "running"}


@router.get("/api/evaluations/runs")
async def list_runs(request: Request, kind: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    sql = "SELECT * FROM eval_runs" + (" WHERE kind = ?" if kind else "") + " ORDER BY created_at DESC LIMIT ?"
    return await st(request).store.query(sql, (kind, limit) if kind else (limit,))


@router.get("/api/evaluations/runs/{run_id}")
async def get_run(run_id: str, request: Request) -> dict[str, Any]:
    s = st(request)
    runs = await s.store.query("SELECT * FROM eval_runs WHERE id = ?", (run_id,))
    if not runs:
        raise HTTPException(404, "run not found")
    inter = await s.store.query(
        "SELECT id, model, question, response, latency_s, total_tokens, status, error, trace_id, metadata FROM interactions WHERE run_id = ? ORDER BY created_at", (run_id,)
    )
    evals = await s.store.query("SELECT interaction_id, evaluator, method, score, passed, threshold, higher_is_better, explanation, evidence, error FROM eval_results WHERE run_id = ?", (run_id,))
    by_inter: dict[str, list] = {}
    for e in evals:
        by_inter.setdefault(e["interaction_id"], []).append(e)
    items = [{**i, "evaluations": by_inter.get(i["id"], [])} for i in inter]
    for it in items:
        it["trace_url"] = None
    if s.tracer.enabled and items:
        base = await asyncio.to_thread(s.tracer.trace_url, "TRACE")
        for it in items:
            it["trace_url"] = base.replace("TRACE", it["trace_id"]) if base and it["trace_id"] else None
    return {**runs[0], "items": items}


@router.post("/api/evaluations/runs/{run_id}/baseline")
async def set_baseline(run_id: str, request: Request) -> dict[str, Any]:
    s = st(request)
    runs = await s.store.query("SELECT kind FROM eval_runs WHERE id = ?", (run_id,))
    if not runs:
        raise HTTPException(404, "run not found")
    await s.store.execute("UPDATE eval_runs SET is_baseline = 0 WHERE kind = ?", (runs[0]["kind"],))
    await s.store.update("eval_runs", run_id, {"is_baseline": 1})
    return {"run_id": run_id, "is_baseline": True}


@router.get("/api/evaluations/compare")
async def compare(request: Request, baseline: str, candidate: str, score_drop: float = 0.05, latency_increase: float = 0.25) -> dict[str, Any]:
    try:
        return await st(request).offline.compare(baseline, candidate, {"score_drop": score_drop, "latency_increase": latency_increase})
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


# ----- RAG ------------------------------------------------------------------------------
@router.post("/api/rag/ingest")
async def rag_ingest(request: Request) -> dict[str, Any]:
    try:
        return await st(request).rag.ingest()
    except ModelError as exc:
        raise HTTPException(503, f"Embedding failed: {exc}. Is '{st(request).settings.embedding_model}' pulled?") from exc


@router.get("/api/rag/stats")
async def rag_stats(request: Request) -> dict[str, Any]:
    return st(request).rag.stats()


@router.post("/api/rag/query")
async def rag_query(body: RAGQueryRequest, request: Request) -> dict[str, Any]:
    s = st(request)
    if s.rag.stats()["chunks"] == 0:
        raise HTTPException(409, "The vector index is empty: call POST /api/rag/ingest first.")
    try:
        return await s.rag.query(body.question, body.model or s.settings.candidate_models[0], body.top_k, evaluate=body.evaluate)
    except ModelError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.post("/api/rag/evaluations")
async def rag_eval(body: RAGEvalRequest, request: Request) -> dict[str, Any]:
    s = st(request)
    run_id = await s.rag.start_eval(body.models or s.settings.candidate_models, body.top_k_values, body.limit)
    return {"run_id": run_id, "status": "running"}


# ----- multi-turn agent -------------------------------------------------------------------
@router.post("/api/agent/chat")
async def agent_chat(body: AgentChatRequest, request: Request) -> dict[str, Any]:
    s = st(request)
    res = await s.agent.chat(body.session_id, body.model or s.settings.candidate_models[0], body.message)
    res["trace_url"] = await asyncio.to_thread(s.tracer.trace_url, res["trace_id"]) if s.tracer.enabled else None
    return res


@router.get("/api/agent/conversations")
async def conversations(request: Request, limit: int = 50) -> list[dict[str, Any]]:
    return await st(request).store.query(
        "SELECT session_id, model, MIN(created_at) AS started_at, MAX(created_at) AS last_at, COUNT(*) / 2 AS turns "
        "FROM conversation_turns GROUP BY session_id ORDER BY last_at DESC LIMIT ?",
        (limit,),
    )


@router.get("/api/agent/conversations/{session_id}")
async def conversation(session_id: str, request: Request) -> dict[str, Any]:
    s = st(request)
    turns = await s.agent.history(session_id)
    inter = await s.store.query("SELECT id, trace_id, latency_s, metadata, status, error FROM interactions WHERE session_id = ? AND source = 'agent' ORDER BY created_at", (session_id,))
    ids = [i["id"] for i in inter]
    evals = []
    if ids:
        marks = ",".join("?" for _ in ids)
        evals = await s.store.query(f"SELECT interaction_id, case_id, evaluator, method, score, passed, explanation, evidence, error FROM eval_results WHERE interaction_id IN ({marks})", ids)
    return {"session_id": session_id, "turns": turns, "interactions": inter, "evaluations": evals}


@router.post("/api/agent/evaluations")
async def agent_eval(body: AgentEvalRequest, request: Request) -> dict[str, Any]:
    s = st(request)
    run_id = await s.agent.start_eval(body.models or s.settings.candidate_models, body.limit)
    return {"run_id": run_id, "status": "running"}


# ----- fault injection (Phase 13) ------------------------------------------------------
@router.get("/api/chaos")
async def get_chaos(request: Request) -> dict[str, Any]:
    return {k: v.model_dump() for k, v in st(request).adapter.faults.items()}


@router.post("/api/chaos")
async def set_chaos(body: ChaosRequest, request: Request) -> dict[str, Any]:
    s = st(request)
    s.adapter.set_fault(body.model, Fault(mode=body.mode, delay_s=body.delay_s, probability=body.probability))
    return {k: v.model_dump() for k, v in s.adapter.faults.items()}
