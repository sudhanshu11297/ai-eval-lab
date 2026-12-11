# Phase 8: Prometheus metrics

## 1. The problem

Langfuse tells you everything about one request. It does not cheaply answer
"what is P95 latency per model over the last hour?", "is the error rate rising?"
or "wake me up if it doubles". Those are **aggregate, numeric, time-series**
questions, and the standard tool for them is Prometheus.

## 2. Why Prometheus, and how it works

- The backend exposes current counter values as text at `GET /metrics`.
- Prometheus **scrapes** (pulls) that endpoint on a fixed interval (see prometheus.yml) and stores the time series.
- You query with **PromQL**: `rate()` turns ever-growing counters into per-second rates; `histogram_quantile()` turns histogram buckets into percentiles.
- Grafana (Phase 9) draws PromQL results and evaluates alert rules.

### The cardinality rule (most important lesson of this phase)

Every unique combination of label values is a separate time series kept in
memory. `model` (3 values), `purpose` (4), `status` (2), `reason` (5) are fine.
**`user_id`, `session_id`, `trace_id`, prompt text or the question are never
labels**: millions of values would exhaust Prometheus memory and make queries
slow. Per-user or per-request detail belongs in Langfuse. HTTP metrics use the
*route template* (`/api/interactions/{interaction_id}`), not the raw URL, for the
same reason. A unit test (`test_metrics_have_no_user_ids`) enforces this.

## 3. The metrics

| Metric | Type | Labels | Answers |
|---|---|---|---|
| `http_requests_total` | counter | method, route, status | traffic, 4xx/5xx |
| `http_request_duration_seconds` | histogram | method, route | API latency |
| `http_active_requests` | gauge | none | concurrency now |
| `http_rate_limited_total` | counter | route | 429s |
| `llm_requests_total` | counter | model, purpose, status | model throughput, error rate |
| `llm_failed_requests_total` | counter | model, reason | timeout / unavailable / empty_response / invalid_output / error |
| `llm_inference_duration_seconds` | histogram | model, purpose | P50/P95/P99 latency |
| `llm_tokens_total` | counter | model, type (input/output) | token usage |
| `llm_output_tokens_per_second` | histogram | model | decode speed |
| `llm_estimated_cost_usd_total` | counter | model | hypothetical cost |
| `llm_active_requests` | gauge | model | in-flight model calls |
| `eval_results_total` | counter | evaluator, mode, result | pass/fail/error counts |
| `eval_duration_seconds` | histogram | evaluator, method | evaluator cost |
| `eval_score` | histogram | evaluator | score distribution |
| `online_eval_queue_depth` | gauge | none | async backlog |
| `online_eval_dropped_total` | counter | none | load shedding |
| `rag_retrieval_duration_seconds` | histogram | none | embedding + vector search time |
| `rag_generation_duration_seconds` | histogram | model | RAG answer time |
| `host_cpu_usage_percent`, `host_memory_bytes{state}` | gauge | state | machine pressure (as seen by the backend container) |
| `backend_process_resident_memory_bytes`, `backend_process_cpu_percent` | gauge | none | backend process |

Histogram buckets for model latency go from 0.25 s to 180 s, because laptop
inference is slow; default web buckets (max 10 s) would put every answer in `+Inf`
and make P95 meaningless.

## 4. Architecture

```
backend /metrics ◄── scrape every 15s ── Prometheus :9090 ◄── PromQL ── Grafana :3001
   ▲
   ├── ObservabilityMiddleware: http_* metrics, rate limiting, request id
   ├── ModelGateway: llm_* metrics
   ├── EvaluationEngine: eval_* metrics
   ├── RAGService: rag_* metrics
   └── HostCollector (psutil): host_* and backend_process_* at scrape time
```

## 5. Files

```
backend/app/observability/metrics.py    every metric definition + HostCollector
backend/app/middleware.py               HTTP metrics, TokenBucket rate limiter
infra/prometheus/prometheus.yml         scrape config (backend:8000, every 15s)
```

## 6. Function by function

- `ObservabilityMiddleware.dispatch`: assigns `X-Request-ID`, binds it to logs, applies the token bucket on POST `/api/ask`, `/api/rag/query`, `/api/agent/chat` (429 + `Retry-After`), times the request and labels it with the matched route template.
- `TokenBucket`: refills `RATE_LIMIT_PER_MINUTE/60` tokens per second per client IP. Rejected requests never reach a model.
- `ModelGateway.call`: increments `llm_active_requests` around the call, then records outcome, latency, tokens, tokens/s, cost; on failure, `llm_failed_requests_total{reason}`.
- `HostCollector.collect`: a custom Prometheus collector; values are read when Prometheus scrapes, so there is no background thread.

## 7. Commands

```bash
curl -s localhost:8000/metrics | grep -E '^llm_|^eval_' | head -30
open http://localhost:9090            # Prometheus UI (Docker stack)
```

Queries to type in Prometheus → *Query* (switch to *Graph*):

```promql
# requests per second per model
sum by (model) (rate(llm_requests_total{purpose="answer"}[5m]))

# P95 answer latency per model
histogram_quantile(0.95, sum by (le, model) (rate(llm_inference_duration_seconds_bucket{purpose="answer"}[5m])))

# error rate per model
sum by (model) (rate(llm_requests_total{status="error"}[5m])) / sum by (model) (rate(llm_requests_total[5m]))

# output tokens per second per model (throughput, all calls)
sum by (model) (rate(llm_tokens_total{type="output"}[5m]))

# failures by reason
sum by (reason) (increase(llm_failed_requests_total[1h]))

# what share of online judgments fail, per evaluator
sum by (evaluator) (increase(eval_results_total{mode="online",result="fail"}[30m]))
  / sum by (evaluator) (increase(eval_results_total{mode="online",result=~"pass|fail"}[30m]))
```

Every query above and every Grafana panel was checked against a real Prometheus
3.17 scraping this backend.

## 8. How to verify

- Prometheus → *Status → Target health*: `ai-eval-backend` is **UP**.
- Run `python scripts/load_test.py --users 3 --duration 60 --no-eval`, then the latency query above shows one line per model.
- `curl -s localhost:8000/metrics | grep -c user-demo` returns `0`.

## 9. What Langfuse shows

The same requests, individually. Use metrics to notice ("P95 for mistral jumped at
14:05") and traces to explain ("those requests had 3,000-token contexts").

## 10. What Prometheus / Grafana show

Raw series in Prometheus; Phase 9 builds the dashboard and alerts on top.

## 11. Trade-offs and limitations

- `rate()` needs at least two scrapes inside the window; with very low traffic, short windows show gaps. That is normal.
- Counters reset when the backend restarts; `rate()`/`increase()` handle resets, raw values do not.
- Percentiles from histograms are estimates (linear interpolation inside a bucket). Exact per-run percentiles are computed from stored rows in the offline summary; the two will differ slightly.
- Cost is a counter of *hypothetical* prices. Local inference is "free"; the number shows what the same tokens would cost on a hosted API.

## 12. Exercise

Write a PromQL query for "average input tokens per answer, per model" using
`llm_tokens_total{type="input"}` and `llm_requests_total{purpose="answer"}`.
(Hint: divide two `rate()`s; filter both to comparable purposes.) Then explain
why the answer is slightly off (judge calls also consume input tokens).
