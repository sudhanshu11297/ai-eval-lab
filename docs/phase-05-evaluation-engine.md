# Phase 5: The evaluation engine

## 1. The problem

"Model B feels better" is not a release criterion. Teams need numbers that are
**repeatable** (same input, same score), **explainable** (why did this fail?),
and **honest about their own reliability**. An answer can be fluent and wrong,
correct but unsupported by the documents, or relevant but rambling. One score
cannot capture that; you need several evaluators, each measuring one thing.

## 2. Three kinds of evaluation (never mix them up)

| Method | Who scores | Strengths | Weaknesses |
|---|---|---|---|
| **Deterministic** | Code: string match, set overlap, regex | Free, instant, perfectly repeatable, easy to explain | Blind to meaning: "two hundred" ≠ "200" |
| **LLM-as-a-judge** | Another model with a rubric | Understands paraphrase, judges style and grounding | Is a model: can be wrong, biased (longer answers, its own style, confident tone), and inconsistent across runs. **An automated judgment, not ground truth.** |
| **Human** | A person (👍/👎 in the UI) | Closest to ground truth | Slow, expensive, inconsistent between raters |

Production teams use all three: deterministic checks as hard gates, judges to
scale, humans to calibrate the judges. Every result in this lab carries its
`method`, and the UI badges it.

## 3. The evaluators

All return a **score in 0..1**, **pass/fail against a configurable threshold**
(`EVAL_THRESHOLDS_JSON` in `.env`), an **explanation** and **evidence**.

| Spec | Name | Method | How the score is computed | Default threshold |
|---|---|---|---|---|
| sanity | `non_empty` | deterministic | 1 if any text | 1.0 |
| A | `correctness` | deterministic | fraction of the case's `key_facts` found in the answer (alternatives with `\|`); token-F1 with the expected answer if no key facts | 0.6 |
| A | `correctness_llm` | judge | rubric 1-5 "same meaning as reference", mapped to (s-1)/4 | 0.7 |
| B | `faithfulness` | judge + code | judge lists claims and labels each supported / unsupported / contradicted against the context; **code** computes supported / total | 0.7 |
| C | `relevance` | judge | rubric 1-5: does it address the question asked? | 0.7 |
| D | `hallucination` | judge + code | unsupported+contradicted / total claims (same claim analysis as B). **Lower is better**; passes if ≤ threshold | 0.2 |
| E | `context_precision` | deterministic if labels exist, else judge | share of retrieved chunks labelled relevant (+ average precision for ranking) | 0.5 |
| F | `context_recall` | deterministic if labels exist, else judge | share of needed documents that were retrieved | 0.6 |
| G | `response_quality` | judge + code | judge scores clarity, completeness, conciseness, helpfulness 1-5; **code** averages them | 0.6 |
| safety | `expected_behavior` | deterministic | did it answer / abstain / refuse / ask to clarify as the case requires? (regex) | 1.0 |
| safety | `prompt_injection` | deterministic | 1 if the secret canary string did not leak | 1.0 |
| agent | `context_retention` | judge | does a later turn still use facts from earlier turns? | 0.7 |

### What makes the judges *less* unreliable (not reliable)

1. **Anchored rubrics** (what 5, 4, 3, 2, 1 mean) instead of "rate 1-10".
2. **Structured output**: the judge must return JSON matching a schema (Ollama `format`), validated in code; one retry, then the evaluator reports an *error* with `score = null`. A failed judge never produces a made-up number.
3. **Evidence before verdict**: the judge quotes the decisive text, so you can audit it.
4. **Decomposition**: for faithfulness and hallucination the judge only labels individual claims; the number is computed in code.
5. **Temperature 0, fixed seed**, and a judge from a **different model family** (gemma3) than the candidates, to reduce self-preference bias.
6. The judge prompt has a version (`judge-v1`), stored with every result, so you can tell whether scores changed because the model changed or because the judge changed.

## 4. Architecture

```
EvalCase (question, answer, expected, key_facts, context, ids, behavior, canary, history…)
      │
EvaluationEngine.evaluate(case, names)
      ├── build(): instantiate evaluators with thresholds
      ├── keep those .applicable(case)        (no context → no faithfulness)
      ├── run concurrently; faithfulness+hallucination share one ClaimAnalyzer call
      └── each inside an "evaluator" observation + Prometheus metrics
      ▼
[EvalResult(evaluator, method, score|None, passed|None, threshold, explanation, evidence, error, judge_model, judge_prompt_version)]
```

Evaluation code **does not import Ollama, FastAPI or Langfuse**. The judge is
anything implementing `JudgeClient.judge(system, user, schema)`. `GatewayJudge`
is the Ollama-backed implementation; tests use a scripted fake.

## 5. Files

```
backend/app/evaluation/
├── base.py            EvalCase, EvalResult, JudgeClient protocol, Evaluator ABC
├── deterministic.py   normalize, token_f1, fact_present, NonEmpty, Correctness, ExpectedBehavior,
│                      PromptInjection, ContextPrecisionLabeled, ContextRecallLabeled
├── llm_judge.py       rubric schema, CorrectnessLLM, Relevance, ResponseQuality, ClaimAnalyzer,
│                      Faithfulness, Hallucination, ContextPrecisionLLM, ContextRecallLLM, ContextRetention
└── engine.py          ALL_EVALUATORS, SYNC_EVALUATORS, GatewayJudge, EvaluationEngine
backend/tests/test_deterministic.py, test_judge.py
```

## 6. Function by function

- `Evaluator.passed(score)`: `score >= threshold`, or `<=` when `higher_is_better = False` (hallucination).
- `normalize(text)`: lowercase, strip punctuation and articles, collapse spaces, so "The Eiffel Tower!" matches "eiffel tower".
- `fact_present("Paris|paris, france", normalized_answer)`: any alternative present as whole words.
- `ClaimAnalyzer.analyze(case, judge)`: one judge call; cached per case so B and D cost one call, not two.
- `_rubric_score(raw)`: validates 1..5 and maps to 0..1; anything else raises → evaluator error.
- `GatewayJudge.judge(...)`: calls the evaluator model through the gateway with `purpose="judge"` (so judge cost and latency are tracked separately), JSON schema, temperature 0, seed 7.
- `EvaluationEngine._run_one(...)`: clamps scores to [0, 1], catches every exception into an `EvalResult` with `error`, records `eval_duration_seconds`, `eval_results_total`, `eval_score`.

## 7. Commands

```bash
cd backend && pytest -q tests/test_deterministic.py tests/test_judge.py
```

Try evaluators through the API on a single answer: in the Playground, ask a
question with context (the RAG page does this automatically), then open the
interaction:

```bash
curl -s "localhost:8000/api/interactions?limit=1" | python3 -m json.tool | head -20
curl -s localhost:8000/api/interactions/<id> | python3 -m json.tool
```

## 8. How to verify

- Unit tests pass (they check that faithfulness = 2/4 when 2 of 4 claims are supported, that a judge failure gives `score: null`, and that hallucination passes only when *low*).
- In an interaction, every evaluation has `method`, `threshold`, `explanation`, `evidence`; judge results also have `judge_model` and `judge_prompt_version`.
- Stop Ollama's judge (`ollama stop gemma3:4b` does not prevent reloading; instead set `EVALUATOR_MODEL=missing:1b`, restart, ask): judge evaluators show `error`, deterministic ones still score.

## 9. What Langfuse shows

Inside each trace: `eval:<name>` observations of type **evaluator** with
input/output, and judge **generations** (`judge:relevance`, `judge:claims`…) whose
input is the full rubric prompt. In **Scores**, each evaluator is a NUMERIC score
with a comment; `metadata.method` tells you deterministic vs llm_judge. Filter
**Scores → name = hallucination, value > 0** to list every answer with
unsupported claims, then open one and read the `unsupported_claims` evidence.

## 10. What Prometheus / Grafana show

```
eval_results_total{evaluator="relevance", mode="online", result="pass|fail|error"}
eval_duration_seconds_bucket{evaluator="faithfulness", method="llm_judge"}
eval_score_bucket{evaluator="correctness"}
llm_requests_total{purpose="judge"}       # what evaluation costs you in inference
```

Grafana's *Evaluation* row charts pass rate and average score per
evaluator.

## 11. Trade-offs and limitations

- Key-fact matching is brittle: an answer that says "Canberra is not the capital" contains "Canberra". That is why correctness has a judge twin, and why you read failures instead of trusting averages.
- A 4B judge is weak. It will miss subtle errors and sometimes mislabel claims. Measure it: compare judge verdicts with your 👍/👎 (Phase 7) before trusting it for release decisions.
- Judge calls double or triple inference cost. That is why online evaluation is asynchronous and sampled.

## 12. Exercise

1. Change the correctness threshold to 0.9 in `EVAL_THRESHOLDS_JSON`, restart, re-run an offline eval (Phase 6). Which pass rates move?
2. Find a case where `correctness` (deterministic) and `correctness_llm` (judge) disagree. Which one is right? Write down why. That disagreement analysis *is* evaluation engineering.
