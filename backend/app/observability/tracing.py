"""
Langfuse tracing (Phase 4), built on the Langfuse Python SDK v5 (OpenTelemetry based).

Vocabulary, as Langfuse uses it:
  Trace       - one end-to-end interaction (one user question, one eval item).
  Observation - any step inside a trace. Three kinds matter here:
     span        a timed step (e.g. "evaluate", "retrieve")
     generation  a span that is an LLM call; carries model, tokens, cost
     event       a point-in-time marker (no duration)
    Observations nest: trace -> span -> generation, like a call stack.
    v5 adds typed spans such as "evaluator", "retriever", "agent".
  Session     - a group of traces that belong together (a chat conversation),
                linked by a shared session_id.
  Score       - a number/label attached to a trace or observation: an evaluator
                result, a human thumbs-up, etc.

This module wraps the SDK so the rest of the app never imports Langfuse directly,
and so that everything still works (as a no-op) when Langfuse isn't configured.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from ..logging_config import get_logger

log = get_logger(__name__)


class _NoopObservation:
    """Stands in for a Langfuse observation when tracing is disabled."""

    def __init__(self, trace_id: str | None = None) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex
        self.id = uuid.uuid4().hex[:16]

    def update(self, **_: Any) -> None:
        return None

    def score(self, **_: Any) -> None:
        return None


class Tracer:
    def __init__(
        self,
        *,
        public_key: str = "",
        secret_key: str = "",
        base_url: str = "",
        public_url: str = "",
        environment: str = "local",
        release: str | None = None,
    ) -> None:
        self.public_url = public_url.rstrip("/")
        self.base_url = base_url.rstrip("/")
        self.client = None
        self._project_id: str | None = None
        if public_key and secret_key:
            from langfuse import Langfuse  # imported lazily: optional dependency at runtime

            self.client = Langfuse(
                public_key=public_key,
                secret_key=secret_key,
                base_url=base_url,
                environment=environment,
                release=release,
            )
            log.info("langfuse_enabled", base_url=base_url)
        else:
            log.warning("langfuse_disabled", detail="LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY not set")

    @property
    def enabled(self) -> bool:
        return self.client is not None

    # ----- traces & observations ----------------------------------------------------
    @contextmanager
    def trace(
        self,
        name: str,
        *,
        input: Any = None,
        session_id: str | None = None,
        user_id: str | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        version: str | None = None,
    ) -> Iterator[Any]:
        """Start a new trace whose root observation is a span called `name`.

        propagate_attributes() stamps session_id / user_id / tags onto the root AND
        every child observation created inside the block, which is how Langfuse
        groups traces into sessions and filters by user.
        """
        if not self.client:
            yield _NoopObservation()
            return
        from langfuse import propagate_attributes

        str_meta = {k: str(v) for k, v in (metadata or {}).items()}
        with propagate_attributes(
            session_id=session_id, user_id=user_id, tags=tags, trace_name=name, metadata=str_meta, version=version
        ):
            with self.client.start_as_current_observation(name=name, as_type="span", input=input) as root:
                yield root

    @contextmanager
    def observation(self, name: str, *, as_type: str = "span", **kwargs: Any) -> Iterator[Any]:
        """A child observation of whatever observation is current (via contextvars)."""
        if not self.client:
            yield _NoopObservation()
            return
        with self.client.start_as_current_observation(name=name, as_type=as_type, **kwargs) as obs:  # type: ignore[arg-type]
            yield obs

    @contextmanager
    def attach(self, trace_id: str, parent_observation_id: str | None, name: str, *, as_type: str = "span", **kwargs: Any) -> Iterator[Any]:
        """Add an observation to an EXISTING trace later, from a different task.
        Online evaluation uses this: the judge runs after the user already got the
        answer, but its span still appears inside the original trace."""
        if not self.client:
            yield _NoopObservation(trace_id)
            return
        ctx: dict[str, str] = {"trace_id": trace_id}
        if parent_observation_id:
            ctx["parent_span_id"] = parent_observation_id
        with self.client.start_as_current_observation(trace_context=ctx, name=name, as_type=as_type, **kwargs) as obs:  # type: ignore[arg-type]
            yield obs

    # ----- scores -------------------------------------------------------------------
    def score(
        self,
        *,
        trace_id: str,
        name: str,
        value: float | str,
        comment: str | None = None,
        observation_id: str | None = None,
        data_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not self.client:
            return
        try:
            self.client.create_score(
                trace_id=trace_id,
                observation_id=observation_id,
                name=name,
                value=value,
                comment=comment,
                data_type=data_type,  # type: ignore[arg-type]
                metadata=metadata,
            )
        except Exception as exc:  # tracing must never break the request path
            log.warning("langfuse_score_failed", error=repr(exc), score=name)

    # ----- prompts & datasets (thin pass-throughs) -----------------------------------
    def get_prompt(self, name: str, *, fallback: str, label: str = "production") -> Any | None:
        if not self.client:
            return None
        try:
            return self.client.get_prompt(name, label=label, fallback=fallback, cache_ttl_seconds=60)
        except Exception as exc:
            log.warning("langfuse_prompt_fetch_failed", prompt=name, error=repr(exc))
            return None

    def trace_url(self, trace_id: str) -> str | None:
        if not self.client or not trace_id:
            return None
        if self._project_id is None:
            try:
                projects = self.client.api.projects.get()
                self._project_id = projects.data[0].id if projects.data else ""
            except Exception:
                self._project_id = ""
        if not self._project_id:
            return f"{self.public_url}/trace/{trace_id}"
        return f"{self.public_url}/project/{self._project_id}/traces/{trace_id}"

    def flush(self) -> None:
        if self.client:
            self.client.flush()

    def shutdown(self) -> None:
        if self.client:
            self.client.shutdown()
