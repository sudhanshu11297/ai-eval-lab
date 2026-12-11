# Phase 7: Online evaluation (synchronous and asynchronous) and human feedback

## 1. The problem

Offline datasets cover the questions *you* thought of. Real users ask other
things, phrase them differently, and models drift (a new model digest, a changed
prompt, a new document set). **Online evaluation** scores live production
traffic, so you learn about quality problems from metrics instead of from angry
users. It has no expected answer, so it relies on reference-free evaluators
(relevance, quality, faithfulness to the supplied context) and on human feedback.

## 2. Synchronous vs asynchronous

| | Synchronous (in the request) | Asynchronous (after the response) |
|---|---|---|
| Runs | `non_empty`, `prompt_injection`, `expected_behavior` | `relevance`, `response_quality`; plus `faithfulness` + `hallucination` when context exists; `correctness*` when a reference exists; `context_retention` for conversations |
| Cost | microseconds, no model call | several judge calls (seconds each on a laptop) |
| Can block or fix the answer? | Yes (a guardrail could refuse to return a leaked canary) | No, it observes and alerts |
| User waits? | No noticeable delay | Not at all |

Rule of thumb used by production teams: **guardrails sync, quality async**.

## 3. Production patterns in this code

- **Sampling**: `ONLINE_EVAL_SAMPLE_RATE` (1.0 here; 0.05-0.2 is common in production) caps judge cost.
- **Bounded queue with load shedding**: `ONLINE_EVAL_QUEUE_SIZE`. When full, new jobs are **dropped and counted** (`online_eval_dropped_total`) instead of growing memory or slowing users. The response tells you which happened: `online_evaluation: "queued" | "sampled_out" | "dropped" | "skipped"`.
- **Same trace**: the worker attaches its spans and scores to the original request's trace id, so the answer and its later judgment sit together in Langfuse.
- **Human feedback**: 👍/👎 is stored and sent as a `user_feedback` BOOLEAN score; it is the label you use to check whether the judge agrees with people.

## 4. Architecture

```
POST /api/ask ─► model ─► sync checks ─► response to user
                                  │
                                  └─► OnlineEvaluator.submit(job)
                                         │ (sample? queue full?)
                                         ▼
                                  asyncio.Queue ─► worker(s) ─► EvaluationEngine (judge)
                                                                   │
                                   SQLite eval_results ◄───────────┤
                                   Langfuse scores on same trace ◄─┤
                                   Prometheus eval_* metrics ◄─────┘
POST /api/feedback {trace_id, interaction_id, value 0|1, comment}
```

## 5. Files

```
backend/app/services/online_eval.py   OnlineEvaluator (submit, workers, evaluator_names)
backend/app/services/playground.py     calls sync evaluators, then submit()
backend/app/services/common.py         record_evals(): local rows + Langfuse scores
backend/app/api/routes.py              POST /api/feedback
frontend/src/pages/Playground.tsx      shows sync results at once, polls for online results, 👍/👎
```

## 6. Function by function

- `OnlineEvaluator.submit(...)`: random draw against the sample rate → `sampled_out`; `queue.put_nowait` → `queued`, or `QueueFull` → `dropped` + metric.
- `_worker()`: takes a job, opens an `online-evaluation` span under the model's span with `tracer.attach(...)`, runs the evaluators, records results, updates the queue-depth gauge. Exceptions are logged and the worker continues; one bad job never kills the worker.
- `evaluator_names(case)`: picks only evaluators whose inputs exist.
- `stop()` (on shutdown) cancels workers; unfinished jobs are lost by design (they are samples, not transactions).

## 7. Commands

```bash
# ask once and watch the online results arrive
curl -s localhost:8000/api/ask -H 'content-type: application/json' \
  -d '{"question":"Explain what an index is in a database.","mode":"single","models":["llama3.2:3b"]}' \
  | python3 -c "import json,sys; r=json.load(sys.stdin)['results'][0]; print(r['interaction_id'], r['online_evaluation'])"

curl -s localhost:8000/api/interactions/<interaction_id> | python3 -m json.tool | grep -E '"evaluator"|"mode"|"score"'
```

Now overload it: set `ONLINE_EVAL_QUEUE_SIZE=2` in `.env`, restart, and run
`python scripts/load_test.py --users 5 --duration 60`. Some answers will report
`dropped`.

## 8. How to verify

- The Ask response returns before any judge call finishes (compare its latency with the judge generations' timestamps in Langfuse).
- `GET /api/interactions/{id}` first shows only `mode: online` sync rows (non_empty…), then the judge rows.
- `curl -s localhost:8000/metrics | grep online_eval` shows the queue depth falling back to 0.
- Give 👍 in the Playground, then `GET /api/interactions/{id}` shows the `feedback` row.

## 9. What Langfuse shows

Open the trace: under `model:<name>` there is a later `online-evaluation` span
(note its start time is *after* the generation ended), containing `judge:*`
generations. **Scores**: judge scores plus `user_feedback` (true/false) with your
comment. Useful views: filter traces by `user_feedback = false` and read the
judge scores on them: if the judge said 1.0 while the user said 👎, your judge is
miscalibrated for that kind of question.

## 10. What Prometheus / Grafana show

```
online_eval_queue_depth                          # gauge: backlog
online_eval_dropped_total                        # counter: load shedding
eval_results_total{mode="online",result="fail"}  # quality failures on live traffic
```

The alert **Online evaluation fail rate above 50%** (Phase 9) fires on
`eval_results_total{mode="online"}`. Grafana's *Online evaluation queue* panel
shows backlog building during the load test.

## 11. Trade-offs and limitations

- Sampling means a specific bad answer may never be evaluated. Combine with user feedback and with "evaluate 100% of a risky segment" rules.
- The in-memory queue disappears on restart. Production systems use a durable queue (Redis streams, SQS, Kafka) and idempotent workers.
- With one judge on the same laptop as the candidates, judge work competes for the same GPU. Under load, answers get slower because of evaluation. That is a real production effect too (shared inference capacity), and why teams often run judges on separate capacity.
- Human feedback is sparse and biased (unhappy users click more). Treat it as a signal, not a metric of overall quality.

## 12. Exercise

Ask 10 varied questions, give honest 👍/👎 to each, then compute by hand: on how
many did the judge's `relevance` pass/fail agree with you? That agreement rate is
the first number you should know before trusting a judge.
