# Phase 9: Grafana dashboards and alerts

## 1. The problem

Metrics no one looks at do not exist. Teams need one screen that answers "is the
system healthy and are the models behaving?" in ten seconds, and **alerts** that
notice problems when no one is looking.

## 2. Why Grafana, and why provisioning

Grafana queries Prometheus and draws panels; it also evaluates alert rules.
Everything here is **provisioned from files** (datasource, dashboard, alert
rules), not clicked together, so the whole monitoring setup is version-controlled
and reproducible: `docker compose up` gives you the same dashboard every time.

## 3. The dashboard: "LLM Lab: Models, Evaluation & System"

Variable `$model` (from `label_values(llm_requests_total, model)`) filters model panels.

| Row | Panels |
|---|---|
| **Overview** | request throughput, model error rate, P95 answer latency, active requests, online eval queue, eval pass rate |
| **Model comparison** | requests/s by model; error rate by model; P50/P95/P99 latency by model; P95 comparison bar; output tokens/s; median decode speed; token usage; failures by reason; estimated cost by model |
| **HTTP** | requests by route, status codes (429s visible), P95 latency by route |
| **Evaluation** | pass rate by evaluator, average score by evaluator, results over time (pass/fail/error), evaluator duration P95, online queue + dropped |
| **RAG** | retrieval latency P50/P95, RAG generation latency P95 by model |
| **System** | CPU usage (host and backend), memory (host used/available, backend RSS) |

Colours follow the same per-model assignment as the React dashboard; status
panels use green/amber/red thresholds *and* text, not colour alone.

## 4. Alerts

| Alert | Condition | For | Why |
|---|---|---|---|
| **Model P95 latency above threshold** | P95 of `llm_inference_duration_seconds{purpose="answer"}` > `LLM_LATENCY_ALERT_SECONDS` (default 15 s) per model | 2 m | Users abandon slow answers; on a laptop, also means memory pressure / CPU fallback |
| **Model error rate above threshold** | error share of `llm_requests_total` > `LLM_ERROR_RATE_ALERT` (default 0.1) per model | 2 m | Model crashed, not pulled, timing out |
| **Online evaluation fail rate above 50%** | fail / (pass+fail) of `eval_results_total{mode="online"}` over 30 m, per evaluator | 5 m | Quality drift on live traffic, the alert classic monitoring would never give you |

`for:` avoids paging on a single slow request. `noDataState: OK` means "no traffic"
is not an incident. The thresholds come from `.env`: Grafana's entrypoint copies
the provisioning files and substitutes them at start.

There is no contact point configured (no email/Slack in a local lab), so alerts
appear in **Alerting → Alert rules** as *Pending* then *Firing*. Adding a contact
point is a 2-minute exercise in the Grafana UI.

## 5. Files

```
infra/grafana/provisioning/datasources/prometheus.yml   datasource uid "prometheus"
infra/grafana/provisioning/dashboards/dashboards.yml    loads dashboards from /var/lib/grafana/dashboards
infra/grafana/dashboards/llm-lab-overview.json          the dashboard (33 panels)
infra/grafana/provisioning/alerting/alerts.yaml         3 alert rules, folder "LLM Lab"
docker-compose.yml (grafana service)                    threshold substitution, admin password from .env
```

## 6. How the pieces fit

- The datasource has a fixed `uid: prometheus`, which every panel references. Never depend on auto-generated IDs in provisioned files.
- Each alert rule (folder *LLM Lab*) has query **A** (PromQL, one series per model/evaluator) and expression **C** (`threshold`). Grafana evaluates every minute and keeps one alert instance per series, so you see *which* model is slow.
- Panels use `$__rate_interval`, which Grafana sizes from the scrape interval so `rate()` always has enough samples.

## 7. Commands

```bash
docker compose up -d prometheus grafana
open http://localhost:3001          # admin / GRAFANA_ADMIN_PASSWORD from .env
```

It opens as the home dashboard (also under Dashboards → *LLM Lab*). Generate traffic:

```bash
python scripts/load_test.py --users 4 --duration 120
```

## 8. How to verify

- Every panel has data after the load test (RAG panels need a RAG query first).
- **Make an alert fire**: set `LLM_LATENCY_ALERT_SECONDS=2` in `.env`, `docker compose up -d grafana` (recreates it with the new value), run the load test for 3 minutes. *Alerting → Alert rules → Model P95 latency* goes Normal → Pending → **Firing**, one instance per model above 2 s. Put the value back afterwards.
- Make the error alert fire: `python scripts/failure_scenarios.py --only timeout,unavailable,empty` several times in a row.

## 9. What Langfuse shows

When an alert fires, go to Langfuse and filter traces by the model and time
window: the latency alert tells you *that* mistral is slow; the traces tell you
*which* requests and why (long prompts, `finish_reason: length`, cold model load).

## 10. Trade-offs and limitations

- Static thresholds are simple and fine for a lab; production teams often alert on SLO burn rate instead ("we are consuming our monthly error budget 10× too fast").
- An eval-fail-rate alert is only as good as the judge behind it; a judge outage shows as `result="error"`, which is excluded from the ratio on purpose (otherwise a broken judge would look like a quality incident).
- Host CPU/memory are measured from inside the backend container on macOS, i.e. the Docker VM, not the whole Mac. Ollama runs natively, so watch Activity Monitor for its memory.

## 11. Exercise

Add a fourth alert, *Online eval queue backing up*: `online_eval_queue_depth > 20`
for 5 minutes. Add it in `alerts.yaml` (copy a rule, new `uid`), restart Grafana,
and trigger it with `ONLINE_EVAL_QUEUE_SIZE=100` plus the load test.
