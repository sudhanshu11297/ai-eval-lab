# AI Evaluation & Observability Lab

A local, hands-on lab for learning how production AI teams **evaluate, monitor, debug and improve** LLM systems: multi-model comparison, deterministic and LLM-as-a-judge evaluators, offline and online evaluation, RAG and multi-turn agent evaluation, with Langfuse, Prometheus and Grafana. Everything runs on your machine; no API keys, no data leaves it.

![Architecture: Ollama runs natively on the Mac; the React dashboard, FastAPI backend, Langfuse, Prometheus and Grafana run in Docker Compose](docs/images/architecture.png)

## Screenshots

All screenshots below come from a real local run on a MacBook Air; nothing is mocked.

**Overview**: live traffic, latency and per-model performance (the error spike is the deliberate failure-scenario tests from phase 13).

![Dashboard overview](docs/images/dashboard-overview.png)

**Model comparison**: one offline evaluation run across qwen2.5:3b, llama3.2:3b and mistral:7b.

![Model comparison](docs/images/dashboard-comparison.png)

**RAG evaluation**: a retrieval-augmented answer with its retrieved chunks, distances and evaluator scores.

![RAG evaluation](docs/images/dashboard-rag.png)

**Grafana**: the provisioned LLM lab dashboard fed by Prometheus.

![Grafana dashboard](docs/images/grafana.png)

## What's inside

| Layer | Technology |
|---|---|
| Models | Ollama (native, uses the Apple GPU): `qwen2.5:3b`, `llama3.2:3b`, `mistral:7b`; judge `gemma3:4b`; embeddings `nomic-embed-text` |
| Backend | FastAPI, Pydantic, async httpx, tenacity retries, structlog JSON logs, SQLite results store, Chroma vector DB |
| Evaluation | 12 evaluators (correctness, faithfulness, relevance, hallucination, context precision/recall, response quality, expected behaviour, prompt injection, context retention…), each 0-1 + pass/fail + explanation + evidence, labelled deterministic / llm_judge / human |
| Tracing | Langfuse v4 (self-hosted): traces, spans, generations, sessions, synthetic users, prompt versions, datasets, experiments, scores, human feedback |
| Metrics | Prometheus 3.17 (no high-cardinality labels), Grafana 13.4 dashboard (33 panels) and 3 alerts |
| Frontend | React 19, TypeScript, Vite, Recharts: 7 pages (Overview, Playground, Evaluation, Comparison, RAG, Multi-turn, Observability) |
| Infra | Docker Compose with health checks, named volumes, env-based secrets |

## Phases (each guide covers: problem, why, architecture, files, code, commands, verification, Langfuse, Prometheus/Grafana, trade-offs, exercise)

| Phase | Topic | Guide |
|---|---|---|
| 1 | Project setup and Ollama | [phase-01](docs/phase-01-setup-and-ollama.md) |
| 2 | FastAPI backend, modular model adapters | [phase-02](docs/phase-02-backend-and-model-adapters.md) |
| 3 | React multi-model playground | [phase-03](docs/phase-03-react-playground.md) |
| 4 | Langfuse tracing | [phase-04](docs/phase-04-langfuse-tracing.md) |
| 5 | Evaluation engine (deterministic + LLM judge) | [phase-05](docs/phase-05-evaluation-engine.md) |
| 6 | Offline evaluation, datasets, regression testing | [phase-06](docs/phase-06-offline-evaluation.md) |
| 7 | Online evaluation (sync + async), human feedback | [phase-07](docs/phase-07-online-evaluation.md) |
| 8 | Prometheus metrics | [phase-08](docs/phase-08-prometheus-metrics.md) |
| 9 | Grafana dashboards and alerts | [phase-09](docs/phase-09-grafana-dashboards-alerts.md) |
| 10 | RAG evaluation (top-K comparison) | [phase-10](docs/phase-10-rag-evaluation.md) |
| 11 | Multi-turn agent evaluation | [phase-11](docs/phase-11-multi-turn-agent-evaluation.md) |
| 12 | Docker Compose for everything | [phase-12](docs/phase-12-docker-compose.md) |
| 13 | Failure scenarios, regression gates, load testing | [phase-13](docs/phase-13-failure-scenarios-and-load.md) |

## Quick start (macOS, Apple Silicon)

Prerequisites: [Ollama](https://ollama.com/download) and [Docker Desktop](https://www.docker.com/products/docker-desktop/), about 25 GB free disk.

```bash
cd ~/Desktop/ai-eval-lab
./scripts/init_env.sh             # creates .env with random secrets (never commit it)
./scripts/pull_models.sh          # ~11 GB of models, once
docker compose up -d --build      # first run 5-15 min
docker compose ps                 # wait for "healthy"
```

| Open | URL | Login |
|---|---|---|
| Dashboard | http://localhost:8080 | |
| API docs | http://localhost:8000/docs | |
| Langfuse | http://localhost:3000 | `LANGFUSE_INIT_USER_EMAIL` / `LANGFUSE_INIT_USER_PASSWORD` in `.env` |
| Grafana | http://localhost:3001 | `admin` / `GRAFANA_ADMIN_PASSWORD` in `.env` |
| Prometheus | http://localhost:9090 | |

First things to try:

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python scripts/check_ollama.py                                   # models answer, judge returns JSON
python scripts/run_offline_eval.py --limit 5 --baseline          # small offline run
python scripts/failure_scenarios.py --only empty,timeout,rate_limit
python scripts/load_test.py --users 3 --duration 60              # watch Grafana meanwhile
```

Tests (no models needed; a fake Ollama server is started automatically):

```bash
pip install -r backend/requirements-dev.txt && cd backend && pytest -q
```

## Layout

```
backend/        FastAPI app (app/), tests, Dockerfile
frontend/       React dashboard, nginx config, Dockerfile
datasets/       qa (34 cases), rag (18), multi-turn (8 conversations)
rag/docs/       knowledge base for the RAG module (fictional "NimbusDB")
infra/          prometheus.yml, Grafana provisioning, dashboard JSON, alerts
config/         pricing.json (hypothetical prices for cost estimates)
scripts/        init_env, pull_models, check_ollama, run_offline_eval, regression_check,
                failure_scenarios, load_test
docs/           the 13 phase guides
```

## Rules this project follows

- Credentials only in environment variables; `.env` is git-ignored and generated locally.
- Evaluation scores are always computed, never hard-coded; a failed evaluator reports `score: null`, not a guess.
- LLM-as-a-judge results are labelled as automated judgments, kept separate from deterministic checks and human feedback, and are **not** ground truth.
- No high-cardinality Prometheus labels (no user IDs, session IDs or prompt text); per-request detail lives in Langfuse.
- User IDs are synthetic (`user-demo-001`, `eval-runner`).
- Every chart is drawn from real backend responses; there is no mock data in the frontend.

## Known limitations

- Laptop inference is slow: a full offline run (34 cases × 3 models + judges) takes on the order of an hour. Start with `--limit 5`.
- A 4B judge is weak and noisy. Compare it with your own 👍/👎 before trusting it.
- Costs are hypothetical (local inference is free); they show what the same tokens would cost on a hosted API.
- Single-machine dev setup: no TLS, no backups, default resource limits.
