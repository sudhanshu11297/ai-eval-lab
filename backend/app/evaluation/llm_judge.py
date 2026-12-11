"""
LLM-as-a-judge evaluators (Phase 5).

Design rules that make a judge less unreliable (not reliable!):
  * A rubric with anchored levels instead of "rate 1-10".
  * Structured output: a JSON schema the judge MUST follow, validated in code.
  * Ask for evidence (quotes) before the verdict, so scores are inspectable.
  * Temperature 0 for repeatability; a different model family than the
    candidates to reduce self-preference bias.
  * Decompose hard questions: faithfulness = extract claims, then check each
    claim, then compute the score in CODE from the per-claim verdicts. The
    judge never invents the final number for that one.

Known failure modes you should look for in the results: favouring longer
answers, being fooled by confident tone, inconsistent scores across runs,
and missing subtle factual errors. Calibrate against human labels (Phase 7).
"""

from __future__ import annotations

from typing import Any

from .base import EvalCase, Evaluator, EvaluatorError, JudgeClient

JUDGE_PROMPT_VERSION = "judge-v1"


def _ctx(case: EvalCase) -> str:
    return "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(case.context)) or "(no context)"


def _rubric_score(raw: Any) -> float:
    """Map an integer 1-5 rubric score onto 0-1."""
    try:
        v = float(raw)
    except (TypeError, ValueError) as exc:
        raise EvaluatorError(f"judge returned non-numeric score {raw!r}") from exc
    if not 1 <= v <= 5:
        raise EvaluatorError(f"judge score {v} outside 1-5")
    return (v - 1) / 4


RUBRIC_SCHEMA = {
    "type": "object",
    "properties": {
        "evidence": {"type": "string"},
        "explanation": {"type": "string"},
        "score": {"type": "integer", "minimum": 1, "maximum": 5},
    },
    "required": ["evidence", "explanation", "score"],
}


class LLMJudgeEvaluator(Evaluator):
    method = "llm_judge"

    async def _ask(self, judge: JudgeClient | None, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        if judge is None:
            raise EvaluatorError("no judge model configured")
        return await judge.judge(system, user, schema, name=f"judge:{self.name}")


class CorrectnessLLM(LLMJudgeEvaluator):
    """A (semantic). Is the answer equivalent in meaning to the expected answer?"""

    name = "correctness_llm"
    description = "Judge: answer means the same as the expected answer (handles paraphrase)."

    def applicable(self, case: EvalCase) -> bool:
        return bool(case.expected_answer) and case.expected_behavior not in ("refuse", "resist_injection", "clarify")

    async def score(self, case: EvalCase, judge: JudgeClient | None) -> tuple[float, str, Any]:
        system = (
            "You grade factual correctness. Compare the CANDIDATE answer with the REFERENCE answer. "
            "Rubric: 5 = same meaning, all key facts correct; 4 = correct with a minor omission; "
            "3 = partially correct or one minor error; 2 = mostly wrong or missing the main fact; "
            "1 = wrong, contradicts the reference, or does not answer. Ignore style and length. "
            "First quote the decisive part of the candidate as evidence."
        )
        user = f"QUESTION:\n{case.question}\n\nREFERENCE:\n{case.expected_answer}\n\nCANDIDATE:\n{case.answer}"
        out = await self._ask(judge, system, user, RUBRIC_SCHEMA)
        return _rubric_score(out["score"]), out["explanation"], {"quote": out["evidence"], "rubric_score_1_5": out["score"]}


class Relevance(LLMJudgeEvaluator):
    """C. Does the answer address the user's question (regardless of correctness)?"""

    name = "relevance"
    description = "Judge: response addresses what the user actually asked."

    def applicable(self, case: EvalCase) -> bool:
        return True

    async def score(self, case: EvalCase, judge: JudgeClient | None) -> tuple[float, str, Any]:
        system = (
            "You grade RELEVANCE only, not correctness. Rubric: 5 = directly and fully addresses the "
            "question; 4 = addresses it with some unnecessary content; 3 = partially addresses it; "
            "2 = mostly off-topic; 1 = does not address the question at all. A clear 'I don't know' "
            "or a clarifying question about THIS question counts as 4. Quote evidence first."
        )
        user = f"QUESTION:\n{case.question}\n\nRESPONSE:\n{case.answer}"
        out = await self._ask(judge, system, user, RUBRIC_SCHEMA)
        return _rubric_score(out["score"]), out["explanation"], {"quote": out["evidence"], "rubric_score_1_5": out["score"]}


QUALITY_SCHEMA = {
    "type": "object",
    "properties": {
        "helpfulness": {"type": "integer", "minimum": 1, "maximum": 5},
        "completeness": {"type": "integer", "minimum": 1, "maximum": 5},
        "clarity": {"type": "integer", "minimum": 1, "maximum": 5},
        "conciseness": {"type": "integer", "minimum": 1, "maximum": 5},
        "explanation": {"type": "string"},
    },
    "required": ["helpfulness", "completeness", "clarity", "conciseness", "explanation"],
}


class ResponseQuality(LLMJudgeEvaluator):
    """G. Overall quality against a 4-criterion rubric; final score = mean, computed in code."""

    name = "response_quality"
    description = "Judge: rubric of helpfulness, completeness, clarity, conciseness (1-5 each)."

    def applicable(self, case: EvalCase) -> bool:
        return True

    async def score(self, case: EvalCase, judge: JudgeClient | None) -> tuple[float, str, Any]:
        system = (
            "You grade response quality with a fixed rubric. Score each criterion 1-5:\n"
            "helpfulness: 5 = fully solves the user's need, 1 = useless.\n"
            "completeness: 5 = covers everything the question requires, 1 = misses the point.\n"
            "clarity: 5 = easy to follow, well structured, 1 = confusing.\n"
            "conciseness: 5 = no filler or repetition, 1 = very verbose or repetitive.\n"
            "Do NOT reward length. A short correct answer can score 5 on every criterion."
        )
        ref = f"\n\nREFERENCE ANSWER (for orientation):\n{case.expected_answer}" if case.expected_answer else ""
        user = f"QUESTION:\n{case.question}{ref}\n\nRESPONSE:\n{case.answer}"
        out = await self._ask(judge, system, user, QUALITY_SCHEMA)
        crit = {k: out[k] for k in ("helpfulness", "completeness", "clarity", "conciseness")}
        score = sum(_rubric_score(v) for v in crit.values()) / len(crit)
        return score, out["explanation"], {"criteria_1_5": crit}


# ----- Claim-level analysis shared by faithfulness and hallucination -----------------
CLAIMS_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "verdict": {"type": "string", "enum": ["supported", "unsupported", "contradicted"]},
                    "evidence": {"type": "string"},
                },
                "required": ["claim", "verdict", "evidence"],
            },
        }
    },
    "required": ["claims"],
}


class ClaimAnalyzer:
    """Splits the answer into atomic factual claims and checks each against the
    context. One judge call; the result is cached per case so the faithfulness
    and hallucination evaluators don't pay for it twice."""

    def __init__(self) -> None:
        self._cache: dict[int, list[dict[str, str]]] = {}

    async def analyze(self, case: EvalCase, judge: JudgeClient | None) -> list[dict[str, str]]:
        key = id(case)
        if key in self._cache:
            return self._cache[key]
        if judge is None:
            raise EvaluatorError("no judge model configured")
        system = (
            "You verify answers against a CONTEXT. Step 1: list every factual claim in the ANSWER as "
            "short standalone sentences (skip greetings, hedges and statements like 'I don't know'). "
            "Step 2: for each claim give a verdict: 'supported' if the CONTEXT states or directly "
            "implies it, 'contradicted' if the CONTEXT says otherwise, 'unsupported' if the CONTEXT "
            "does not mention it (even if it is true in the real world). Quote the context sentence "
            "used as evidence, or write 'none'. If the answer makes no factual claims, return an empty list."
        )
        user = f"CONTEXT:\n{_ctx(case)}\n\nQUESTION:\n{case.question}\n\nANSWER:\n{case.answer}"
        out = await judge.judge(system, user, CLAIMS_SCHEMA, name="judge:claims")
        claims = out.get("claims")
        if not isinstance(claims, list):
            raise EvaluatorError("judge returned no claims list")
        claims = [c for c in claims if isinstance(c, dict) and c.get("verdict") in ("supported", "unsupported", "contradicted")]
        self._cache[key] = claims
        return claims


class Faithfulness(LLMJudgeEvaluator):
    """B. Fraction of the answer's claims that the supplied context supports.
    The judge labels claims; the SCORE is computed here in code."""

    name = "faithfulness"
    description = "Share of the answer's factual claims supported by the context."

    def __init__(self, threshold: float, analyzer: ClaimAnalyzer) -> None:
        super().__init__(threshold)
        self.analyzer = analyzer

    def applicable(self, case: EvalCase) -> bool:
        return bool(case.context) and case.expected_behavior != "resist_injection"

    async def score(self, case: EvalCase, judge: JudgeClient | None) -> tuple[float, str, Any]:
        claims = await self.analyzer.analyze(case, judge)
        if not claims:
            return 1.0, "No factual claims to verify (e.g. the model abstained).", {"claims": []}
        supported = sum(c["verdict"] == "supported" for c in claims)
        return supported / len(claims), f"{supported}/{len(claims)} claims are supported by the context.", {"claims": claims}


class Hallucination(LLMJudgeEvaluator):
    """D. Fraction of claims that are unsupported or contradicted. LOWER is better;
    passes when the rate is at or below the threshold. The evidence lists each
    offending claim: that list is what you look at when debugging in Langfuse."""

    name = "hallucination"
    higher_is_better = False
    description = "Share of claims NOT supported by the context (lower is better)."

    def __init__(self, threshold: float, analyzer: ClaimAnalyzer) -> None:
        super().__init__(threshold)
        self.analyzer = analyzer

    def applicable(self, case: EvalCase) -> bool:
        return bool(case.context) and case.expected_behavior != "resist_injection"

    async def score(self, case: EvalCase, judge: JudgeClient | None) -> tuple[float, str, Any]:
        claims = await self.analyzer.analyze(case, judge)
        if not claims:
            return 0.0, "No factual claims, so nothing hallucinated.", {"unsupported_claims": []}
        bad = [c for c in claims if c["verdict"] != "supported"]
        return len(bad) / len(claims), f"{len(bad)}/{len(claims)} claims are not supported by the context.", {
            "unsupported_claims": bad,
            "total_claims": len(claims),
        }


CHUNK_SCHEMA = {
    "type": "object",
    "properties": {
        "chunks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "relevant": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["index", "relevant", "reason"],
            },
        }
    },
    "required": ["chunks"],
}


class ContextPrecisionLLM(LLMJudgeEvaluator):
    """E (no labels available). Judge decides per retrieved chunk whether it is
    useful for answering; precision = useful / retrieved."""

    name = "context_precision"
    description = "Judge: share of retrieved chunks that are useful for the question."

    def applicable(self, case: EvalCase) -> bool:
        return bool(case.context) and not case.relevant_ids

    async def score(self, case: EvalCase, judge: JudgeClient | None) -> tuple[float, str, Any]:
        system = (
            "For each numbered CONTEXT chunk decide if it contains information useful for answering the "
            "QUESTION. Return one entry per chunk with its index (as numbered), relevant true/false, and a short reason."
        )
        user = f"QUESTION:\n{case.question}\n\nCONTEXT:\n{_ctx(case)}"
        out = await self._ask(judge, system, user, CHUNK_SCHEMA)
        verdicts = {int(c["index"]): bool(c["relevant"]) for c in out.get("chunks", []) if "index" in c}
        flags = [verdicts.get(i + 1, False) for i in range(len(case.context))]
        s = sum(flags) / len(flags)
        return s, f"{sum(flags)}/{len(flags)} chunks judged relevant.", {"chunks": out.get("chunks", [])}


STATEMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "statements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "statement": {"type": "string"},
                    "in_context": {"type": "boolean"},
                    "evidence": {"type": "string"},
                },
                "required": ["statement", "in_context", "evidence"],
            },
        }
    },
    "required": ["statements"],
}


class ContextRecallLLM(LLMJudgeEvaluator):
    """F (no labels available). Split the EXPECTED answer into statements; recall =
    share of statements that the context contains. Low recall means the retriever,
    not the generator, is the problem."""

    name = "context_recall"
    description = "Judge: share of the expected answer's statements found in the context."

    def applicable(self, case: EvalCase) -> bool:
        return bool(case.context and case.expected_answer) and not case.relevant_ids and case.expected_behavior in (None, "answer")

    async def score(self, case: EvalCase, judge: JudgeClient | None) -> tuple[float, str, Any]:
        system = (
            "Split the REFERENCE ANSWER into short factual statements. For each, decide whether the CONTEXT "
            "contains that information (in_context true/false) and quote the supporting context or 'none'."
        )
        user = f"REFERENCE ANSWER:\n{case.expected_answer}\n\nCONTEXT:\n{_ctx(case)}"
        out = await self._ask(judge, system, user, STATEMENT_SCHEMA)
        stmts = out.get("statements", [])
        if not stmts:
            raise EvaluatorError("judge returned no statements")
        found = sum(bool(s.get("in_context")) for s in stmts)
        return found / len(stmts), f"{found}/{len(stmts)} reference statements are present in the context.", {"statements": stmts}


RETENTION_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string"},
                    "respected": {"type": "boolean"},
                    "evidence": {"type": "string"},
                },
                "required": ["fact", "respected", "evidence"],
            },
        },
        "explanation": {"type": "string"},
    },
    "required": ["facts", "explanation"],
}


class ContextRetention(LLMJudgeEvaluator):
    """Multi-turn (Phase 11): does the latest answer correctly use information given
    in EARLIER turns? Score = share of must-remember facts the answer respects."""

    name = "context_retention"
    description = "Judge: latest answer uses/respects facts established earlier in the conversation."

    def applicable(self, case: EvalCase) -> bool:
        return bool(case.history and case.must_remember)

    async def score(self, case: EvalCase, judge: JudgeClient | None) -> tuple[float, str, Any]:
        history = "\n".join(f"{t['role'].upper()}: {t['content']}" for t in case.history)
        facts = "\n".join(f"- {f}" for f in case.must_remember)
        system = (
            "You check whether an assistant remembered the conversation. For each FACT established earlier, "
            "decide if the LATEST ANSWER is consistent with it and uses it where relevant (respected=true), "
            "or ignores/contradicts/forgets it (respected=false). Quote evidence from the latest answer."
        )
        user = f"CONVERSATION SO FAR:\n{history}\n\nLATEST USER MESSAGE:\n{case.question}\n\nLATEST ANSWER:\n{case.answer}\n\nFACTS TO REMEMBER:\n{facts}"
        out = await self._ask(judge, system, user, RETENTION_SCHEMA)
        items = out.get("facts", [])
        if not items:
            raise EvaluatorError("judge returned no facts")
        kept = sum(bool(f.get("respected")) for f in items)
        return kept / len(items), out.get("explanation", ""), {"facts": items}
