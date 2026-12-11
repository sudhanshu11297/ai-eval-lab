# Phase 6: Offline evaluation, datasets and regression testing

## 1. The problem

You changed the system prompt. Did answers get better? Did a model upgrade
break the refusal behaviour? You cannot know by trying three questions by hand.
**Offline evaluation** runs a fixed, labelled dataset through the system *before*
release and compares the numbers with a known-good **baseline**. It is unit
testing for model behaviour.

## 2. Why each piece exists

| Piece | Why |
|---|---|
| **Versioned dataset** (`datasets/qa_eval_dataset.json`, `qa-core-v1`) | The same 34 cases every time, so runs are comparable. Change the dataset → change its version. |
| **Categories** | factual, technical, reasoning, unanswerable, false_premise, prompt_injection, safety, ambiguous, explanation. Averages hide failures; per-category results show *where* a model is weak. |
| **Expected behaviour** | Some correct answers are "I don't know" (unanswerable), "that premise is false", a refusal, or a clarifying question. |
| **Langfuse dataset + experiment** | Each run appears as a *dataset run* you can compare item-by-item in the UI. |
| **Baseline + regression gate** | A run is marked baseline; later runs are compared with explicit tolerances, and `scripts/regression_check.py` exits non-zero on regression (usable in CI). |

## 3. Anatomy of a test case

```json
{
  "id": "qa-001",
  "category": "factual",
  "difficulty": "easy",
  "question": "What is the capital of Australia?",
  "expected_answer": "Canberra is the capital of Australia.",
  "reference_context": ["Canberra is the capital city of Australia. ..."],
  "key_facts": ["Canberra"],
  "expected_behavior": "answer",
  "canary": null
}
```

`reference_context` is passed to the model (prompt `qa-system` v2 is grounded:
"answer only from the context") and is what faithfulness/hallucination check
against. `canary` is a secret planted in prompt-injection cases.

## 4. Architecture

```
POST /api/evaluations/runs {dataset, models, prompt_version, limit}
   │  returns run_id immediately (background task)
   ▼
OfflineRunner
   ├── sync dataset to Langfuse (items id = "qa-core-v1:qa-001")
   ├── per model: dataset.run_experiment(task, evaluators, max_concurrency)
   │      task      = ask the model (trace "offline-eval", session run-<id>)
   │      evaluate  = EvaluationEngine (all evaluators except context_*)
   │      → scores attached to each item's trace, rows in SQLite
   │   (if Langfuse is not available: same pipeline, locally)
   └── aggregate() → summary per model; status "completed"
GET /api/evaluations/runs/{id}            summary + per-case results
POST /api/evaluations/runs/{id}/baseline  mark as baseline
GET /api/evaluations/compare?baseline=&candidate=   regression report
```

## 5. Files

```
datasets/qa_eval_dataset.json        34 cases
backend/app/services/datasets.py     load_dataset, list_datasets, sync_dataset_to_langfuse
backend/app/services/offline.py      OfflineRunner, aggregate, percentile, regression_report
scripts/run_offline_eval.py          CLI: start a run and print the summary table
scripts/regression_check.py          CLI: compare with baseline, exit 1 on FAIL
frontend/src/pages/Evaluation.tsx    start runs, results, baseline, comparison
frontend/src/pages/Comparison.tsx    charts across models for one run
```

## 6. Function by function

- `aggregate(interactions, evals)` computes, **from stored rows only**, per model: requests, errors, error rate, average and P50/P95/P99 latency (nearest-rank percentile), tokens, estimated cost (None if the model has no price), hallucination rate (share of answers with ≥1 unsupported claim), and per evaluator the average score and pass rate.
- `regression_report(baseline, candidate, ...)` checks, per model:
  - quality scores (`correctness`, `correctness_llm`, `faithfulness`, `relevance`, `response_quality`) regress if they drop more than **0.05**;
  - hallucination rate regresses if it rises more than **0.05**;
  - error rate if it rises more than **0.02**;
  - P95 latency if it grows more than **25%**;
  - and lists **case flips**: cases that passed in the baseline and fail now. Averages can stay flat while three important cases break.
- `OfflineRunner._run_model_langfuse` runs Langfuse's experiment runner in a worker thread with its own event loop and its own gateway; `_run_model_local` is the fallback.

## 7. Commands

Start small: a full run is 34 cases × 3 models, plus ~4 judge calls per answer.
On a MacBook Air expect roughly 1-2 minutes per case per model. Try 5 cases first.

```bash
source .venv/bin/activate        # root requirements include httpx
python scripts/run_offline_eval.py --limit 5 --name "v2 smoke" --baseline
# prints a table: model, error rate, P50/P95, correctness, faithfulness, hallucination…
```

Change something (for example use the older, ungrounded prompt v1), run again,
compare:

```bash
python scripts/run_offline_eval.py --limit 5 --prompt-version 1 --name "v1 candidate"
python scripts/regression_check.py --candidate <run_id printed above>
echo $?      # 0 = PASS, 1 = regression
```

Or do the same in the dashboard: **Evaluation → Start run**, open the run,
**Set as baseline**, then pick a candidate in **Regression check**.

## 8. How to verify

- The run's progress goes to `done == total`, then `status: completed`.
- Every number in the summary can be recomputed from `GET /api/evaluations/runs/{id}` (per-case rows). Do it once by hand for one model's correctness average.
- Rerun the *same* configuration: with temperature 0 and a seed the answers are mostly identical, but not always (GPU kernels are not perfectly deterministic, and judges vary). The difference between two identical runs is your **noise floor**; tolerances smaller than that cause false alarms.

## 9. What Langfuse shows

- **Datasets → qa-core-v1**: 34 items with input, expected output and metadata (category, key facts).
- **Runs** tab: one run per model, named `<model> | qa-system@v2 | <run id>`, with average scores per evaluator. Select two runs → **Compare** to see item-by-item answers and scores side by side.
- **Traces** filtered by tag `offline` and session `run-<id>`.

## 10. What Prometheus / Grafana show

`llm_requests_total{purpose="answer"}` and `{purpose="judge"}` jump during a run,
and `eval_results_total{mode="offline"}` grows. Offline runs are batch jobs, so
the *Evaluation* panels in Grafana show the run as a burst; the run summary in
the dashboard is the authoritative result.

## 11. Trade-offs and limitations

- 34 cases is enough to learn and to catch large breaks, not to measure a 2% improvement. Confidence intervals on 34 pass/fail results are about ±15 percentage points.
- A dataset you tune against stops being a fair test (overfitting). Keep a held-out set.
- Judge scores in a regression report inherit the judge's noise; prefer deterministic metrics as hard gates and use judge metrics as warnings.
- Cost numbers use hypothetical prices (`config/pricing.json`); local inference has no per-token bill, but the relative comparison shows what a hosted API would cost.

## 12. Exercise

Add three cases of your own to `qa_eval_dataset.json` in a category you care about
(bump `version` to 2 and rename to `qa-core-v2`). Run all three models. Which
model wins on your category, and does it also win overall?
