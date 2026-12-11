"""
FastAPI application entry point (Phase 2).

Run locally:   uvicorn app.main:app --reload --port 8000   (from backend/)
API docs:      http://localhost:8000/docs   (auto-generated from the Pydantic schemas)
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .api.routes import router
from .config import get_settings
from .logging_config import configure_logging, get_logger
from .middleware import ObservabilityMiddleware
from .observability.metrics import register_host_collector
from .state import build_state

settings = get_settings()
configure_logging(settings.log_level)
log = get_logger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown. Starting the online-eval workers here ties their
    lifetime to the server's; flushing Langfuse on shutdown avoids losing the
    last few traces still sitting in the export buffer."""
    lab = build_state(settings)
    app.state.lab = lab
    register_host_collector()
    # Langfuse may still be starting (first boot runs migrations), so seed the
    # prompts in the background with retries instead of blocking startup.
    sync_task = asyncio.create_task(_sync_prompts_with_retry(lab))
    lab.online.start()
    log.info("startup_complete", candidates=settings.candidate_models, evaluator=settings.evaluator_model, langfuse=lab.tracer.enabled)
    yield
    sync_task.cancel()
    await lab.online.stop()
    await asyncio.to_thread(lab.tracer.shutdown)
    await lab.adapter.aclose()
    lab.store.close()
    log.info("shutdown_complete")


async def _sync_prompts_with_retry(lab, attempts: int = 10, delay_s: float = 30) -> None:  # type: ignore[no-untyped-def]
    if not lab.tracer.enabled:
        return
    for i in range(attempts):
        try:
            ok = await asyncio.to_thread(lab.tracer.client.auth_check)
            if ok:
                await asyncio.to_thread(lab.prompts.sync_to_langfuse)
                log.info("langfuse_prompts_synced")
                return
        except Exception as exc:
            log.warning("langfuse_not_ready", attempt=i + 1, error=repr(exc)[:200])
        await asyncio.sleep(delay_s)


app = FastAPI(title="AI Evaluation & Observability Lab", version="1.0.0", lifespan=lifespan)
app.add_middleware(ObservabilityMiddleware, rate_limit_per_minute=settings.rate_limit_per_minute)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"], expose_headers=["x-request-id"])
app.include_router(router)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception) -> JSONResponse:
    log.exception("unhandled_error", path=request.url.path, error=repr(exc))
    return JSONResponse({"detail": "Internal server error", "error": type(exc).__name__}, status_code=500)
