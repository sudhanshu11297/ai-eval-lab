"""
Ollama adapter (Phase 2): turns Ollama's REST API into the provider-neutral
`ModelAdapter` contract.

Retry policy, and why it is deliberately narrow:
  * Connection errors and HTTP 5xx are retried with exponential backoff
    (0.5 s, 1 s, 2 s ...). These are usually transient: the server restarting,
    or a model being swapped in memory.
  * Timeouts are NOT retried. If a model needed 120 s and timed out, retrying
    doubles the user's wait and the load on an already struggling server.
  * HTTP 404 (model not installed) is NOT retried: it will never succeed.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

from ..logging_config import get_logger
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

log = get_logger(__name__)
NS = 1_000_000_000  # Ollama reports durations in nanoseconds


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.ConnectError | httpx.RemoteProtocolError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500
    return False


class OllamaAdapter(ModelAdapter):
    provider = "ollama"

    def __init__(self, base_url: str, timeout_s: float = 120.0, max_retries: int = 2) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        # One httpx client PER EVENT LOOP. Normally there is only FastAPI's loop,
        # but Langfuse's experiment runner executes tasks in its own thread + loop,
        # and an httpx client must not be shared across loops.
        self._clients: dict[int, httpx.AsyncClient] = {}
        self._digests: dict[str, str] = {}

    def _client(self) -> httpx.AsyncClient:
        loop_id = id(asyncio.get_running_loop())
        client = self._clients.get(loop_id)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout_s, connect=5.0),
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            )
            self._clients[loop_id] = client
        return client

    async def aclose(self) -> None:
        client = self._clients.pop(id(asyncio.get_running_loop()), None)
        if client:
            await client.aclose()

    async def _request(self, method: str, path: str, *, timeout_s: float | None = None, **kwargs: Any) -> httpx.Response:
        """HTTP call with retries; converts transport errors into ModelError types."""
        try:
            async for attempt in AsyncRetrying(
                retry=retry_if_exception(_is_retryable),
                stop=stop_after_attempt(self.max_retries + 1),
                wait=wait_exponential(multiplier=0.5, max=4),
                reraise=True,
            ):
                with attempt:
                    if attempt.retry_state.attempt_number > 1:
                        log.warning("ollama_retry", path=path, attempt=attempt.retry_state.attempt_number)
                    req_kwargs = dict(kwargs)
                    if timeout_s:
                        req_kwargs["timeout"] = httpx.Timeout(timeout_s, connect=5.0)
                    resp = await self._client().request(method, path, **req_kwargs)
                    resp.raise_for_status()
                    return resp
        except httpx.TimeoutException as exc:
            raise ModelTimeoutError(f"Ollama timed out on {path}") from exc
        except httpx.ConnectError as exc:
            raise ModelUnavailableError(f"Cannot reach Ollama at {self.base_url}") from exc
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:300]
            if exc.response.status_code == 404:
                raise ModelUnavailableError(f"Not found (model not pulled?): {body}") from exc
            raise ModelError(f"Ollama HTTP {exc.response.status_code}: {body}") from exc
        raise ModelError("unreachable")  # pragma: no cover

    async def generate(self, model: str, messages: list[ChatMessage], params: GenerationParams) -> GenerationResult:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [m.model_dump() for m in messages],
            "stream": False,
            "options": {"temperature": params.temperature, "num_predict": params.max_tokens},
        }
        if params.seed is not None:
            payload["options"]["seed"] = params.seed
        if params.json_schema is not None:
            payload["format"] = params.json_schema
            # Thinking models (e.g. qwen3) would otherwise emit reasoning first.
            payload["think"] = False

        started = time.perf_counter()
        resp = await self._request("POST", "/api/chat", json=payload, timeout_s=params.timeout_s)
        latency = time.perf_counter() - started
        body = resp.json()
        text = (body.get("message") or {}).get("content", "") or ""

        if not text.strip():
            raise ModelEmptyResponseError(f"{model} returned an empty response")
        if params.json_schema is not None:
            try:
                json.loads(text)
            except json.JSONDecodeError as exc:
                raise ModelInvalidOutputError(f"{model} returned non-JSON output: {text[:120]!r}") from exc

        return GenerationResult(
            model=model,
            model_digest=await self._digest(model),
            provider=self.provider,
            text=text.strip(),
            input_tokens=body.get("prompt_eval_count", 0) or 0,
            output_tokens=body.get("eval_count", 0) or 0,
            latency_s=latency,
            load_s=(body.get("load_duration") or 0) / NS,
            prompt_eval_s=(body.get("prompt_eval_duration") or 0) / NS,
            generation_s=(body.get("eval_duration") or 0) / NS,
            finish_reason=body.get("done_reason", "unknown"),
            raw=body,
        )

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        resp = await self._request("POST", "/api/embed", json={"model": model, "input": texts})
        return resp.json()["embeddings"]

    async def list_models(self) -> list[dict[str, Any]]:
        resp = await self._request("GET", "/api/tags")
        models = resp.json().get("models", [])
        for m in models:
            self._digests[m["name"]] = m.get("digest", "")
        return models

    async def running_models(self) -> list[dict[str, Any]]:
        resp = await self._request("GET", "/api/ps")
        return resp.json().get("models", [])

    async def health(self) -> dict[str, Any]:
        resp = await self._request("GET", "/api/version", timeout_s=5)
        return {"status": "ok", "version": resp.json().get("version")}

    async def _digest(self, model: str) -> str | None:
        name = model if ":" in model else f"{model}:latest"
        if name not in self._digests:
            try:
                await self.list_models()
            except ModelError:
                return None
        d = self._digests.get(name)
        return d[:12] if d else None
