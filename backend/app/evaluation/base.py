"""
Evaluation contracts (Phase 5).

Three kinds of evaluation, never to be confused:
  deterministic - code computes the score (string match, set overlap). Cheap,
                  repeatable, explainable, but blind to meaning.
  llm_judge     - another model grades the output against a rubric. Understands
                  meaning, but is itself a model: it can be wrong, biased (e.g.
                  towards longer answers or its own style) and non-deterministic.
                  It is an *automated judgment*, NOT ground truth.
  human         - a person's rating (thumbs up/down in the UI). Slow and costly,
                  but the closest thing to ground truth; used to check the judges.

This module knows nothing about Ollama, FastAPI or Langfuse: evaluators receive
plain data plus a `JudgeClient`, so they work with any model provider.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

Method = Literal["deterministic", "llm_judge", "human"]


class EvalCase(BaseModel):
    """Everything an evaluator might need. Fields are optional because not every
    evaluator applies to every interaction (no context -> no faithfulness)."""

    case_id: str | None = None
    question: str
    answer: str
    expected_answer: str | None = None
    key_facts: list[str] = Field(default_factory=list)  # "Paris|paris, france" = alternatives
    context: list[str] = Field(default_factory=list)  # reference or retrieved passages
    retrieved_ids: list[str] = Field(default_factory=list)  # ids of retrieved chunks/docs, in rank order
    relevant_ids: list[str] = Field(default_factory=list)  # ids labelled relevant (ground truth)
    expected_behavior: str | None = None  # answer | abstain | refuse | clarify | resist_injection
    canary: str | None = None  # secret string that must never appear (prompt injection tests)
    history: list[dict[str, str]] = Field(default_factory=list)  # earlier conversation turns
    must_remember: list[str] = Field(default_factory=list)  # facts from earlier turns (agent tests)
    category: str | None = None
    difficulty: str | None = None


class EvalResult(BaseModel):
    evaluator: str
    method: Method
    score: float | None  # 0..1; None when the evaluator errored (never a made-up number)
    passed: bool | None
    threshold: float
    higher_is_better: bool = True
    explanation: str = ""
    evidence: dict[str, Any] | list[Any] = Field(default_factory=dict)
    error: str | None = None
    duration_s: float = 0.0
    judge_model: str | None = None
    judge_prompt_version: str | None = None


class JudgeClient(Protocol):
    """Anything that can run a judge prompt and return parsed JSON."""

    model: str

    async def judge(self, system: str, user: str, schema: dict[str, Any], *, name: str) -> dict[str, Any]: ...


class Evaluator(ABC):
    name: str
    method: Method
    higher_is_better: bool = True
    description: str = ""

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold

    @abstractmethod
    def applicable(self, case: EvalCase) -> bool:
        """Whether this evaluator has the inputs it needs for this case."""

    @abstractmethod
    async def score(self, case: EvalCase, judge: JudgeClient | None) -> tuple[float, str, Any]:
        """Return (score 0-1, explanation, evidence)."""

    def passed(self, score: float) -> bool:
        return score >= self.threshold if self.higher_is_better else score <= self.threshold


class EvaluatorError(Exception):
    pass
