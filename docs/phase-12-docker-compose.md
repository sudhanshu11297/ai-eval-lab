# Phase 12: Docker Compose for the whole lab

## 1. The problem

The lab is now 10 processes: backend, frontend, Prometheus, Grafana, and six
Langfuse services. Starting them by hand, in the right order, with matching
secrets, is error-prone. A new team member should get a working system with one
command, and a restart should not lose data.

## 2. Why each Compose feature is used

| Feature | Why |
|---|---|
| **One `docker-compose.yml`** | The whole system, its versions and wiring, in one reviewed file. |
| **`.env` + `scripts/init_env.sh`** | Credentials only in environment variables; the script generates random secrets with `openssl rand` so nothing is shared or committed (`.env` is in `.gitignore`). |
| **Health checks + `depends_on: condition: service_healthy`** | The backend starts only once Langfuse answers its health endpoint; Grafana only once Prometheus is ready. "Started" is not "ready". |
| **Named volumes** | SQLite results, Chroma index, Prometheus TSDB, Grafana state, and all Langfuse databases survive `docker compose down` / restarts. |
| **Pinned image versions** | Prometheus v3.17.0, Grafana 13.4.0, ClickHouse 26.3.62.3, Postgres 17, Redis 7, Langfuse v4. Unpinned `latest` means a different system every week. |
| **Non-root backend image** | The backend runs as user `lab`; a compromised process cannot modify the image. |
| **Ollama on the host** | Docker on macOS cannot use the Apple GPU (Metal). Ollama runs natively and containers reach it at `host.docker.internal:11434`. An optional `ollama-docker` profile exists for Linux/NVIDIA machines. |

## 3. Services and ports

| Service | URL on your Mac | Purpose | Health check |
|---|---|---|---|
| frontend | http://localhost:8080 | React dashboard (nginx, proxies /api) | `GET /` |
| backend | http://localhost:8000 (`/docs`, `/metrics`) | FastAPI | `/health` |
| langfuse-web | http://localhost:3000 | Langfuse UI + API | `/api/public/health` |
| langfuse-worker | (internal) | ingestion worker | |
| postgres | (internal) | Langfuse users, prompts, datasets | `pg_isready` |
| clickhouse | (internal) | Langfuse traces, observations, scores | `/ping` |
| redis | (internal) | Langfuse queue/cache | `redis-cli ping` |
| minio | http://localhost:9190 | Langfuse event/blob storage (S3 API) | `mc ready` |
| prometheus | http://localhost:9090 | metrics TSDB | `/-/healthy` |
| grafana | http://localhost:3001 | dashboards + alerts | `/api/health` |
| Ollama (native) | http://localhost:11434 | models | |

## 4. Architecture

```
            your Mac (native)                      Docker Desktop VM
   ┌───────────────────────────┐   ┌──────────────────────────────────────────────┐
   │ Ollama :11434  (Metal GPU)│◄──┤ backend :8000 ──► langfuse-web :3000 ─┐       │
   │ browser                   │   │    ▲   ▲                  langfuse-worker     │
   └──────────┬────────────────┘   │    │   └─ prometheus :9090 ◄─ grafana :3001   │
              └──── :8080 ────────►│ frontend (nginx)    postgres clickhouse redis │
                                   │                     minio                     │
                                   └──────────────────────────────────────────────┘
```

## 5. Files

```
docker-compose.yml
.env.example                 every variable, documented; copy → .env
scripts/init_env.sh          create/augment .env, fill CHANGEME with random secrets
backend/Dockerfile           python:3.13-slim, non-root, HEALTHCHECK
frontend/Dockerfile          node:22-alpine build → nginx:stable-alpine
frontend/nginx.conf          SPA + /api proxy to backend:8000
.dockerignore, backend/.dockerignore, frontend/.dockerignore
```

## 6. Key details, explained

- The backend container overrides `OLLAMA_BASE_URL` with `OLLAMA_BASE_URL_DOCKER` and `LANGFUSE_BASE_URL` with `http://langfuse-web:3000` (service name on the Compose network), but trace links still use `LANGFUSE_PUBLIC_URL=http://localhost:3000`, the address *your browser* can open.
- Langfuse **headless initialisation** (`LANGFUSE_INIT_*`) creates the organisation, project, user and API keys on first start, so there is no manual sign-up and the backend's keys are valid immediately.
- Grafana's entrypoint copies provisioning to `/tmp/provisioning` and substitutes the alert thresholds from `.env` before starting.
- MinIO's host port is 9190 because Prometheus owns 9090.

## 7. Commands

```bash
cd ~/Desktop/ai-eval-lab
./scripts/init_env.sh                      # once
ollama serve &                             # or open the Ollama app; must be running natively
./scripts/pull_models.sh                   # once: 3 candidates, judge, embedding model
docker compose up -d --build               # first run: 5-15 min (image pulls + builds)
docker compose ps                          # all "running"/"healthy"
```

Day-to-day:

```bash
docker compose logs -f backend             # structured JSON logs
docker compose restart backend             # after editing .env
docker compose down                        # stop, KEEP data
docker compose down -v                     # stop and DELETE all data (volumes)
```

Memory: the full stack needs about 3-4 GB for containers, plus the loaded model
(2-5 GB). On an 8 GB MacBook Air, give Docker Desktop ~4 GB, close other apps,
and expect `mistral:7b` to be slow. On 16 GB it is comfortable.

## 8. How to verify

```bash
curl -s localhost:8000/health                       # ollama ok, langfuse enabled
curl -s localhost:3000/api/public/health            # Langfuse
curl -s localhost:9090/-/ready                      # Prometheus
curl -s localhost:3001/api/health                   # Grafana
open http://localhost:8080
```

Then the end-to-end check: ask in the Playground → trace appears in Langfuse →
counters move in Grafana. Restart everything (`docker compose down && docker compose up -d`)
and confirm old runs are still on the Evaluation page and old traces in Langfuse.

## 9. What Langfuse shows

After `up`, sign in with `LANGFUSE_INIT_USER_EMAIL` / `LANGFUSE_INIT_USER_PASSWORD`.
Organisation *AI Eval Lab* with project *ai-eval-lab* exists, the Prompts page shows the prompts synced by the
backend (a minute or two after startup), and traces appear as you use the app.

## 10. What Prometheus / Grafana show

Prometheus *Status → Target health*: `ai-eval-backend` and `prometheus` UP. Grafana
opens on the lab dashboard; *Alerting → Alert rules* lists the three rules.

## 11. Trade-offs and limitations

- This is a single-machine development setup: default resource limits, no TLS, services bound to localhost. Production needs TLS, secrets management (Vault, cloud secret stores), backups, resource limits, and Langfuse's production guidance (external Postgres/ClickHouse, S3).
- The first `up` is slow and needs internet for image pulls; after that everything runs offline except image updates.
- Ollama outside Docker means one more thing to start by hand. That is the price of GPU acceleration on macOS.

## 12. Exercise

Run `docker compose down` (no `-v`), then `up -d` again. List what survived
(runs, traces, Grafana annotations, Prometheus history) and which volume holds
each. Then answer: what would you back up in production, and how often?
