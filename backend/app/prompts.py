"""
Prompt versioning (Phase 4).

A prompt is code: changing it changes behaviour, so every answer must record
WHICH prompt version produced it. Otherwise a quality drop after a prompt edit
is impossible to diagnose.

Source of truth:
  * The local PROMPTS dict below is the baseline, always available.
  * On startup the versions are pushed to Langfuse Prompt Management (if
    configured). After that, you can edit a prompt in the Langfuse UI, move
    the "production" label to the new version, and the backend picks it up
    within 60 s without a redeploy. That is the workflow most teams use.

Templates use Langfuse's {{variable}} syntax.
"""

from __future__ import annotations

from dataclasses import dataclass

from .logging_config import get_logger
from .observability.tracing import Tracer

log = get_logger(__name__)

PROMPTS: dict[str, dict[int, str]] = {
    # Plain question answering (Playground / offline eval without context).
    "qa-system": {
        1: "You are a helpful assistant. Answer the user's question.",
        2: (
            "You are a precise technical assistant. Answer the question accurately and concisely "
            "(at most 3 sentences). If context is provided, use ONLY that context; if the context "
            "does not contain the answer, say \"I don't know based on the provided context.\" "
            "Never invent facts, version numbers, or citations.\n\n"
            "Context:\n{{context}}"
        ),
    },
    # RAG answering: the retrieved chunks are injected as {{context}}.
    "rag-system": {
        1: (
            "Answer the question using ONLY the documentation excerpts below. Cite the source "
            "file names in square brackets, e.g. [prometheus.md]. If the excerpts do not contain "
            "the answer, reply exactly: \"I don't know based on the provided documentation.\"\n\n"
            "Documentation excerpts:\n{{context}}"
        ),
    },
    # Conversational agent.
    "agent-system": {
        1: (
            "You are a helpful assistant in a multi-turn conversation. Use earlier turns to resolve "
            "follow-up questions and pronouns. If the user corrects or contradicts an earlier "
            "statement, trust the most recent information and acknowledge the correction. If a "
            "follow-up is ambiguous, ask a short clarifying question instead of guessing."
        ),
    },
}

# Which version is labelled "production" when first pushed to Langfuse.
PRODUCTION_VERSION = {"qa-system": 2, "rag-system": 1, "agent-system": 1}


@dataclass
class ResolvedPrompt:
    name: str
    version: int
    template: str
    source: str  # "langfuse" | "local"
    langfuse_prompt: object | None = None  # passed to generations to link prompt <-> trace

    @property
    def label(self) -> str:
        return f"{self.name}@v{self.version}"

    def compile(self, **variables: str) -> str:
        text = self.template
        for k, v in variables.items():
            text = text.replace("{{" + k + "}}", v)
        # Unfilled variables (e.g. no context) are removed with their heading.
        if "{{context}}" in text:
            text = text.replace("\n\nContext:\n{{context}}", "").replace("{{context}}", "(none)")
        return text


class PromptManager:
    def __init__(self, tracer: Tracer) -> None:
        self.tracer = tracer

    def get(self, name: str, version: int | None = None) -> ResolvedPrompt:
        local_versions = PROMPTS[name]
        if self.tracer.enabled and version is None:
            fallback = local_versions[PRODUCTION_VERSION[name]]
            lf = self.tracer.get_prompt(name, fallback=fallback)
            if lf is not None and not getattr(lf, "is_fallback", False):
                return ResolvedPrompt(name, int(lf.version), lf.prompt, "langfuse", lf)
        v = version or PRODUCTION_VERSION[name]
        if v not in local_versions:
            raise KeyError(f"Prompt {name} has no local version {v}")
        return ResolvedPrompt(name, v, local_versions[v], "local")

    def sync_to_langfuse(self) -> None:
        """Create prompts in Langfuse the first time. Existing prompts are left alone,
        so edits made in the Langfuse UI are never overwritten."""
        client = self.tracer.client
        if client is None:
            return
        for name, versions in PROMPTS.items():
            try:
                client.get_prompt(name, version=1, cache_ttl_seconds=0, max_retries=0)
                continue  # already exists
            except Exception:
                pass
            for v in sorted(versions):
                labels = ["production"] if v == PRODUCTION_VERSION[name] else []
                try:
                    client.create_prompt(
                        name=name, prompt=versions[v], labels=labels, type="text", commit_message=f"seed v{v} from code"
                    )
                    log.info("prompt_created_in_langfuse", prompt=name, version=v, labels=labels)
                except Exception as exc:
                    log.warning("prompt_sync_failed", prompt=name, error=repr(exc))
                    break
