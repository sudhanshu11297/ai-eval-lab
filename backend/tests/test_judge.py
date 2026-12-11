"""LLM-judge evaluators with a scripted judge: checks that scores are COMPUTED in
code from the judge's structured verdicts, and that judge failures give score=None
instead of an invented number."""

import pytest

from app.evaluation.base import EvalCase, EvaluatorError
from app.evaluation.engine import EvaluationEngine
from app.evaluation.llm_judge import ClaimAnalyzer, Faithfulness, Hallucination, _rubric_score
from app.observability.tracing import Tracer


class ScriptedJudge:
    model = "scripted-judge"

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    async def judge(self, system, user, schema, *, name):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


CLAIMS = {
    "claims": [
        {"claim": "A", "verdict": "supported", "evidence": "x"},
        {"claim": "B", "verdict": "unsupported", "evidence": "none"},
        {"claim": "C", "verdict": "contradicted", "evidence": "y"},
        {"claim": "D", "verdict": "supported", "evidence": "z"},
    ]
}


def test_rubric_mapping():
    assert _rubric_score(1) == 0.0
    assert _rubric_score(5) == 1.0
    assert _rubric_score(3) == 0.5
    with pytest.raises(EvaluatorError):
        _rubric_score(9)
    with pytest.raises(EvaluatorError):
        _rubric_score("great")


async def test_faithfulness_and_hallucination_share_one_call():
    judge = ScriptedJudge(CLAIMS)
    analyzer = ClaimAnalyzer()
    c = EvalCase(question="q", answer="a", context=["ctx"])
    f, _, _ = await Faithfulness(0.7, analyzer).score(c, judge)
    h, _, ev = await Hallucination(0.2, analyzer).score(c, judge)
    assert f == 0.5 and h == 0.5
    assert len(ev["unsupported_claims"]) == 2
    assert judge.calls == 1  # cached
    assert not Hallucination(0.2, analyzer).passed(h)  # lower is better


async def test_engine_judge_failure_gives_none_not_a_number():
    engine = EvaluationEngine(ScriptedJudge(RuntimeError("judge down")), {}, Tracer())
    c = EvalCase(question="q", answer="Paris", context=["Paris is the capital"], expected_answer="Paris", key_facts=["Paris"])
    results = {r.evaluator: r for r in await engine.evaluate(c, ["correctness", "faithfulness", "relevance"])}
    assert results["correctness"].score == 1.0  # deterministic still works
    for name in ("faithfulness", "relevance"):
        assert results[name].score is None and results[name].passed is None
        assert "judge down" in results[name].error
