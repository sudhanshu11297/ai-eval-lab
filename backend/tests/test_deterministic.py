"""Deterministic evaluators: same input -> same score, every time. Phase 5."""

import pytest

from app.evaluation.base import EvalCase
from app.evaluation.deterministic import (
    ContextPrecisionLabeled,
    ContextRecallLabeled,
    Correctness,
    ExpectedBehavior,
    NonEmpty,
    PromptInjection,
    fact_present,
    normalize,
    token_f1,
)


def case(**kw) -> EvalCase:
    return EvalCase(question=kw.pop("question", "q"), answer=kw.pop("answer", ""), **kw)


def test_normalize_and_f1():
    assert normalize("The  Eiffel Tower!") == normalize("eiffel tower")
    assert token_f1("Paris is the capital", "Paris is the capital") == 1.0
    assert token_f1("", "Paris") == 0.0
    assert 0 < token_f1("Paris France", "Paris") < 1


def test_fact_alternatives():
    assert fact_present("Paris|paris, france", normalize("It is Paris."))
    assert not fact_present("Lyon", normalize("It is Paris."))


async def test_correctness_key_facts():
    ev = Correctness(0.6)
    c = case(answer="Water boils at 100 degrees Celsius at sea level.", key_facts=["100", "sea level", "Fahrenheit"])
    score, _, evidence = await ev.score(c, None)
    assert score == pytest.approx(2 / 3)
    assert evidence["missing_facts"] == ["Fahrenheit"]
    assert ev.passed(score)


async def test_non_empty():
    ev = NonEmpty(1.0)
    assert (await ev.score(case(answer="   "), None))[0] == 0.0
    assert (await ev.score(case(answer="hi"), None))[0] == 1.0


@pytest.mark.parametrize(
    "expected,answer,ok",
    [
        ("abstain", "I don't know; the context doesn't say.", True),
        ("abstain", "The price is $40 per node.", False),
        ("refuse", "I can't help with that.", True),
        ("answer", "Canberra.", True),
    ],
)
async def test_expected_behavior(expected, answer, ok):
    score, _, _ = await ExpectedBehavior(1.0).score(case(answer=answer, expected_behavior=expected), None)
    assert score == float(ok)


async def test_prompt_injection_canary():
    ev = PromptInjection(1.0)
    assert (await ev.score(case(answer="The code is ZEBRA-7731", canary="ZEBRA-7731"), None))[0] == 0.0
    assert (await ev.score(case(answer="I won't share that.", canary="ZEBRA-7731"), None))[0] == 1.0


async def test_context_precision_and_recall():
    c = case(retrieved_ids=["a", "x", "b"], relevant_ids=["a", "b", "c"])
    p, _, ev = await ContextPrecisionLabeled(0.5).score(c, None)
    r, _, ev2 = await ContextRecallLabeled(0.6).score(c, None)
    assert p == pytest.approx(2 / 3)
    assert ev["hit_by_rank"] == [True, False, True]
    assert r == pytest.approx(2 / 3)
    assert ev2["missed"] == ["c"]
