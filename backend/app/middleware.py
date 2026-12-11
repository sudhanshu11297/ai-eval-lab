"""
HTTP middleware (Phases 2, 8, 13): request IDs, Prometheus HTTP metrics, rate limiting.
"""

from __future__ import annotations

import time
import uuid

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from .observability import metrics as m

# Only expensive endpoints (ones that call models) are rate limited.
RATE_LIMITED_PATHS = ("/api/ask", "/api/rag/query", "/api/agent/chat")


class TokenBucket:
    """Classic token bucket: `capacity` requests burst, refilled at rate/60 per second.
    In-memory and per-process: fine for one backend instance. With several
    replicas you'd keep the buckets in Redis instead."""

    def __init__(self, per_minute: int) -> None:
        self.capacity = float(per_minute)
        self.rate = per_minute / 60.0
        self.buckets: dict[str, tuple[float, float]] = {}

    def allow(self, key: str) -> tuple[bool, float]:
        now = time.monotonic()
        tokens, last = self.buckets.get(key, (self.capacity, now))
        tokens = min(self.capacity, tokens + (now - last) * self.rate)
        if tokens >= 1:
            self.buckets[key] = (tokens - 1, now)
            return True, 0.0
        self.buckets[key] = (tokens, now)
        return False, (1 - tokens) / self.rate


class ObservabilityMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, rate_limit_per_minute: int) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.limiter = TokenBucket(rate_limit_per_minute) if rate_limit_per_minute > 0 else None

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        path = request.url.path

        if self.limiter and request.method == "POST" and path.startswith(RATE_LIMITED_PATHS):
            client = request.client.host if request.client else "unknown"
            allowed, retry_after = self.limiter.allow(client)
            if not allowed:
                m.RATE_LIMITED.labels(path).inc()
                m.HTTP_REQUESTS.labels(request.method, path, "429").inc()
                return JSONResponse(
                    {"detail": "Rate limit exceeded", "retry_after_s": round(retry_after, 1)},
                    status_code=429,
                    headers={"Retry-After": str(max(1, int(retry_after)))},
                )

        started = time.perf_counter()
        m.ACTIVE_REQUESTS.inc()
        status = "500"
        try:
            response = await call_next(request)
            status = str(response.status_code)
            response.headers["x-request-id"] = request_id
            return response
        finally:
            m.ACTIVE_REQUESTS.dec()
            # Use the route TEMPLATE (/api/evaluations/runs/{run_id}), not the raw path,
            # so IDs in URLs don't explode label cardinality.
            route = request.scope.get("route")
            route_label = getattr(route, "path", "unmatched")
            if route_label != "/metrics":
                m.HTTP_REQUESTS.labels(request.method, route_label, status).inc()
                m.HTTP_LATENCY.labels(request.method, route_label).observe(time.perf_counter() - started)
