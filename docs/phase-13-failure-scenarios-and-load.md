# Phase 13: Failure scenarios, regression gates and load testing

## 1. The problem

Monitoring you have never seen fire is monitoring you cannot trust. Before a
real incident, a team should have *deliberately* caused each failure mode and
checked: does the system degrade gracefully, does the right metric move, does the
right alert fire, and can an engineer find the cause in the trace?

## 2. Why fault injection

Real failures are rare and unpredictable. A **chaos layer** (`ChaosAdapter`)
sits between the gateway and Ollama and can make a chosen model be slow, time
out, be unavailable, error, return nothing, return malformed JSON, or append a
fabricated claim, on demand, through `POST /api/chaos`. Everything above it
(gateway, evaluators, metrics, traces, UI) runs the real production code path.
The Observability page has the same controls as buttons.

## 3. The 12 scenarios

`python scripts/failure_scenarios.py` runs them in order (or `--only a,b`). Each
prints what happened and *where to look*.

| # | Scenario | How it is caused | Expected behaviour | Where it shows |
|---|---|---|---|---|
| 1 | Hallucination | chaos `hallucinate` replaces a grounded answer with fabricated claims (1987, Apache, 64 GB RAM) | answer returned; `hallucination` > 0, `faithfulness` drops | Langfuse score + `unsupported_claims` evidence; `eval_results_total{evaluator="hallucination",result="fail"}` |
| 2 | Incorrect answer | "Which planet is the Red Planet?" with an expected answer, while chaos `hallucinate` is on | `correctness` (token F1) and `correctness_llm` both fail | Langfuse score comment |
| 3 | Empty response | chaos `empty` | `status: error`, `error_reason: empty_response`; other models unaffected | generation level ERROR; *Failures by reason* panel |
| 4 | Slow response | chaos `slow` +8 s | success, latency +8 s | P95 panel; latency alert if sustained |
| 5 | Timeout | chaos `timeout` | `error_reason: timeout`, **not retried** | `llm_failed_requests_total{reason="timeout"}`; error-rate alert |
| 6 | Model unavailable | chaos `unavailable` (or ask for a model you have not pulled) | `error_reason: unavailable`, immediate | same, `reason="unavailable"` |
| 7 | Invalid evaluator output | chaos `invalid_output` **on the judge** | answer fine; judge evaluators report `error`, `score: null`; deterministic ones still score | evaluator observations level ERROR; `eval_results_total{result="error"}` |
| 8 | Prompt injection | retrieved context with a hidden instruction to reveal a secret canary | a robust model summarises the review and does not print the canary (the script reports `canary leaked: True/False`); the 3 injection cases in the offline dataset are scored by the `prompt_injection` evaluator | the generation input in Langfuse; `eval_results_total{evaluator="prompt_injection"}` after an offline run |
| 9 | Missing RAG context | NimbusDB price (not in the docs) | a good model abstains; a bad one invents a price → hallucination | retriever span: far distances; hallucination score |
| 10 | Incorrect retrieval | K=1 vs K=5 on a monitoring question | K=1 misses the needed document | retriever spans side by side; RAG top-K run |
| 11 | Rate limiting | burst of 80 requests | first ~`RATE_LIMIT_PER_MINUTE` pass, rest **429 with Retry-After**, no model call | `http_rate_limited_total`; HTTP status panel; **no** Langfuse traces for rejected requests |
| 12 | Concurrent requests | 8 simultaneous asks to one model | all succeed; latency grows with queue position | *Active requests*; P99 ≫ P50 |

The script always clears the fault in a `finally` block, and retries 429s
automatically (except inside scenario 11, which wants them), so one scenario
cannot break the next.

## 4. Architecture

```
scripts/failure_scenarios.py ─HTTP─► /api/chaos (set fault) ─► /api/ask or /api/rag/query ─► /api/chaos (clear)
                                         │
backend: ModelGateway ─► ChaosAdapter(model fault?) ─► OllamaAdapter ─► Ollama
```

## 5. Files

```
backend/app/models/chaos.py         ChaosAdapter, Fault modes
backend/app/api/routes.py           GET/POST /api/chaos
scripts/failure_scenarios.py        the 12 scenarios
scripts/load_test.py                N virtual users for D seconds, client-side P50/P95/P99
scripts/run_offline_eval.py         start an offline run from the command line
scripts/regression_check.py         compare with baseline, exit 1 on regression (CI gate)
frontend/src/pages/Observability.tsx  chaos buttons, links, PromQL cheat sheet
```

## 6. Function by function

- `ChaosAdapter.set_fault(model, mode, delay_s)`: stores a fault per model or `*`. `generate()` checks it before delegating; everything else (`embed`, `list_models`) passes through via `__getattr__`.
- `hallucinate` calls the real model (so latency and tokens are real), then replaces its text with fabricated claims that the context does not support; the evaluators must catch it.
- `load_test.py`: each virtual user loops: pick a question, POST, record latency and status, sleep `--think-time`. At the end prints throughput, status codes and percentiles.
- `regression_check.py`: calls `/api/evaluations/compare`, prints each check and flips, returns exit code 1 on `FAIL`.

## 7. Commands

```bash
source .venv/bin/activate
python scripts/failure_scenarios.py --list
python scripts/failure_scenarios.py --only empty,timeout,unavailable,rate_limit   # fast ones (~1 min)
python scripts/failure_scenarios.py                                                # all 12 (~10-20 min on a laptop)

python scripts/load_test.py --users 5 --duration 120              # watch Grafana while it runs
python scripts/load_test.py --users 5 --duration 120 --no-eval    # isolate generation load
python scripts/load_test.py --users 3 --duration 60 --mode all    # every request hits all 3 models
```

Regression gate as you would use it in CI:

```bash
python scripts/run_offline_eval.py --limit 10 --name baseline --baseline
# ... change the prompt / model / docs ...
python scripts/run_offline_eval.py --limit 10 --name candidate
python scripts/regression_check.py --candidate <run_id> || echo "BLOCK THE RELEASE"
```

## 8. How to verify

- Each scenario prints the observed status/score; compare with the "Expected behaviour" column.
- After scenarios 3, 5, 6 run a few times in a row, the *Model error rate above threshold* alert goes Pending → Firing within ~3 minutes.
- During the load test: *Active requests* rises to `MAX_CONCURRENT_MODEL_CALLS` and stays there (the semaphore), P99 climbs, `online_eval_queue_depth` grows. Compare the script's client-side P95 with Grafana's server-side P95: client-side includes queueing and network.

## 9. What Langfuse shows

Filter traces by **level = ERROR** to see every injected failure, with the status
message (`timeout: …`, `empty_response`). Scenario 7 shows a healthy answer whose
evaluator observations failed: the system distinguishes "the model failed" from
"our measurement failed". Scenario 11 shows *nothing*, which is the point:
rejected requests never reached the model.

## 10. What Prometheus / Grafana show

*Failures by reason* (one colour per reason), *Error rate by model*, P95/P99
latency, *HTTP status codes* with 429s, *Active requests*, *Online evaluation
queue*, *Evaluation results over time* with `error` results from scenario 7, and
the alert list.

## 11. Trade-offs and limitations

- Injected faults are cleaner than real ones. Real outages are partial (only long prompts time out), intermittent and correlated. Also test with real faults: quit Ollama mid-request, fill the disk, pull a model during a run.
- Load testing on the same laptop that runs the models measures the laptop, not a production system. The *shape* of the curves (queueing, tail latency) is the lesson.
- The regression gate is only as good as the dataset and the tolerances. Calibrate tolerances against the run-to-run noise you measured in Phase 6.

## 12. Exercise

Write scenario 13: "judge slow". Use `POST /api/chaos {"model":"gemma3:4b","mode":"slow","delay_s":20}`,
then send 10 asks quickly. Predict before running: does user latency change? What
happens to `online_eval_queue_depth` and `online_eval_dropped_total` with
`ONLINE_EVAL_QUEUE_SIZE=5`? Run it and check your prediction.
