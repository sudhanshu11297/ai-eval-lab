"""
Structured JSON logging (Phase 2).

Every log line is one JSON object, for example:
  {"event": "model_call_finished", "model": "llama3.2:3b", "latency_s": 1.42,
   "trace_id": "4f1c...", "level": "info", "timestamp": "2026-12-11T12:00:00Z"}

Why JSON: log tools (Loki, CloudWatch, Datadog) can filter on fields such as
model or trace_id. The trace_id field is the bridge between a log line and the
matching Langfuse trace: copy it from the log, paste it in Langfuse search.
"""

from __future__ import annotations

import logging
import sys

import structlog


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=level.upper())
    # Quiet noisy libraries; their per-request INFO lines drown out ours.
    for noisy in ("httpx", "httpcore", "chromadb", "opentelemetry"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,  # adds request_id / trace_id bound per request
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level.upper())),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)
