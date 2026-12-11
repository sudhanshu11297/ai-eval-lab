"""Request bodies for the HTTP API (Pydantic validates them; bad input -> HTTP 422)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    mode: Literal["single", "all", "compare"] = "all"
    models: list[str] | None = None  # required for "single"; defaults to all candidates
    session_id: str | None = Field(default=None, max_length=100)
    user_id: str | None = Field(default=None, max_length=100)  # synthetic IDs only
    context: list[str] | None = None
    expected_answer: str | None = None
    prompt_version: int | None = None
    online_eval: bool = True
    temperature: float | None = Field(default=None, ge=0, le=2)


class FeedbackRequest(BaseModel):
    trace_id: str
    interaction_id: str | None = None
    value: Literal[0, 1]  # 1 = thumbs up, 0 = thumbs down
    comment: str | None = Field(default=None, max_length=2000)


class OfflineRunRequest(BaseModel):
    dataset: str = "qa-core-v1"
    models: list[str] | None = None
    prompt_version: int | None = None
    evaluators: list[str] | None = None
    limit: int | None = Field(default=None, ge=1)
    name: str | None = None
    concurrency: int = Field(default=2, ge=1, le=8)


class RAGQueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    model: str | None = None
    top_k: int = Field(default=3, ge=1, le=20)
    evaluate: bool = True


class RAGEvalRequest(BaseModel):
    models: list[str] | None = None
    top_k_values: list[int] = Field(default_factory=lambda: [1, 3, 5])
    limit: int | None = Field(default=None, ge=1)


class AgentChatRequest(BaseModel):
    session_id: str | None = None
    model: str | None = None
    message: str = Field(min_length=1, max_length=4000)


class AgentEvalRequest(BaseModel):
    models: list[str] | None = None
    limit: int | None = Field(default=None, ge=1)


class ChaosRequest(BaseModel):
    model: str  # a model name, or "*" for all models
    mode: Literal["none", "slow", "timeout", "unavailable", "error", "empty", "invalid_output", "hallucinate"]
    delay_s: float = Field(default=0.0, ge=0, le=120)
    probability: float = Field(default=1.0, ge=0, le=1)
