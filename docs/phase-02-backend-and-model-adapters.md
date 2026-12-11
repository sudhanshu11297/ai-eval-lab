# Phase 2: FastAPI backend with three LLMs behind modular adapters

> Learning mode. Every section answers one of the 11 questions: problem, why,
> architecture, folders, code, functions, commands, verification, Langfuse,
> Prometheus/Grafana, exercise.

## 1. The problem

In Phase 1 you talked to Ollama by hand. A real product cannot do that: it needs
one service that accepts a question, sends it to one or several models, survives
slow or broken models, and returns a structured answer with latency, token counts
and errors that the rest of the system (evaluation, dashboards) can rely on.

The trap most teams fall into is writing `httpx.post("http://localhost:11434/api/chat")`
directly inside the request handler. The day you add another provider, add retries,
or want to measure latency per model, that code is copied into ten places. This
phase builds the boundary that prevents that.

## 2. Why each piece exists

| Piece | Why |
|---|---|
| **FastAPI** | Async web framework with automatic request validation (Pydantic) and OpenAPI docs at `/docs`. Async matters: a model call takes seconds, and the server must keep serving other requests meanwhile. |
| **Pydantic models** | The request and response shapes are contracts. A bad request is rejected with HTTP 422 before any model is called. |
| **`ModelAdapter` interface** | The *only* place that knows a provider's wire format. Swap Ollama for another provider by writing one class. |
| **`ModelGateway`** | The one door every model call goes through: concurrency limit, metrics, tracing, cost. Adapters stay dumb; the gateway adds cross-cutting concerns once. |
| **tenacity retries** | Transient failures (connection refused while Ollama restarts, HTTP 5xx) often succeed on retry. Timeouts are *not* retried: a model that took 180 s will most likely take 180 s again. |
| **structlog** | JSON logs with a `request_id` on every line, so one request can be followed through the log. |
| **pydantic-settings** | Every setting comes from environment variables or `.env`; nothing is hard-coded. |

## 3. Architecture

```
          HTTP POST /api/ask
                 │
        ┌────────▼─────────┐
        │  FastAPI route   │  validates AskRequest (Pydantic)
        └────────┬─────────┘
                 │
        ┌────────▼─────────┐
        │ PlaygroundService│  one task per selected model (asyncio.gather)
        └────────┬─────────┘
                 │
        ┌────────▼─────────┐   semaphore (MAX_CONCURRENT_MODEL_CALLS)
        │   ModelGateway   │   metrics, trace span, cost, error → CallOutcome
        └────────┬─────────┘   never raises
                 │
        ┌────────▼─────────┐
        │  ChaosAdapter    │   (Phase 13) can inject faults; passes through by default
        └────────┬─────────┘
                 │
        ┌────────▼─────────┐   retries, timeouts, JSON validation,
        │  OllamaAdapter   │   converts ns → s, maps errors to typed exceptions
        └────────┬─────────┘
                 │ HTTP
            Ollama :11434
```

The key design decision: **the gateway never raises**. It returns a `CallOutcome`
whose `status` is `success` or `error` and whose `error_reason` is one of
`timeout | unavailable | empty_response | invalid_output | error`. When you compare
three models and one of them is down, you still get the other two answers, plus a
clear record of *why* the third failed.

## 4. Folder structure (backend)

```
backend/
├── app/
│   ├── main.py               FastAPI app, lifespan (startup/shutdown), middleware
│   ├── config.py             Settings from env / .env
│   ├── logging_config.py     structlog JSON logging
│   ├── state.py              wires store, tracer, gateway, services together
│   ├── middleware.py         request id, rate limit, HTTP metrics
│   ├── pricing.py            hypothetical cost per token (config/pricing.json)
│   ├── models/
│   │   ├── base.py           ChatMessage, GenerationParams, GenerationResult, errors, ModelAdapter
│   │   ├── ollama.py         OllamaAdapter
│   │   ├── chaos.py          fault injection wrapper (Phase 13)
│   │   └── gateway.py        ModelGateway → CallOutcome
│   ├── api/
│   │   ├── schemas.py        request models
│   │   └── routes.py         all endpoints
│   └── services/playground.py
├── tests/                    pytest, plus a fake Ollama server
├── requirements.txt
└── Dockerfile
```

## 5. The code, function by function

### `models/base.py`
- `GenerationParams`: temperature, seed, max tokens, optional `json_schema`, optional per-call `timeout_s`. Temperature 0 plus a fixed seed makes runs as repeatable as the model allows.
- `GenerationResult`: text, model, model digest (exact weights version), input/output tokens, latency, `tokens_per_second`, `finish_reason`. `finish_reason == "length"` means the answer was cut off by `MAX_OUTPUT_TOKENS`, which matters for evaluation.
- Error classes: `ModelTimeoutError`, `ModelUnavailableError`, `ModelEmptyResponseError`, `ModelInvalidOutputError`. Each has a `.reason` string that becomes a low-cardinality metric label.
- `ModelAdapter` (ABC): `generate()`, `list_models()`, `health()`. Any provider implements these.

### `models/ollama.py`
- `generate()` posts to `/api/chat` with `stream: false`, `think: false`, `options.temperature/seed/num_predict`, and `format` = JSON schema when structured output is requested.
- Ollama reports durations in **nanoseconds**; the adapter converts to seconds and computes decode speed as `eval_count / eval_duration`.
- `_client()` keeps one `httpx.AsyncClient` per event loop (connection pooling; and safe when evaluation runs in a worker thread with its own loop).
- Retries: `tenacity` with exponential backoff on `ConnectError`, `RemoteProtocolError` and HTTP 5xx, up to `OLLAMA_MAX_RETRIES`. HTTP 404 (model not pulled) becomes `ModelUnavailableError` immediately.
- Validation: empty text raises `ModelEmptyResponseError`; when a JSON schema was requested and the text does not parse, `ModelInvalidOutputError`.
- `embed()` calls `/api/embed` (used by RAG). `running_models()` calls `/api/ps`.

### `models/gateway.py`
- `call(model, messages, params, purpose=...)` acquires the semaphore, opens a Langfuse *generation* (Phase 4), calls the adapter, records Prometheus metrics (Phase 8), estimates cost, and returns `CallOutcome`. `purpose` is `answer`, `judge`, `rag`, or `agent`: a small fixed set, safe as a label.

### `services/playground.py`
- `ask()` resolves the prompt version, then runs one task per model concurrently with `asyncio.gather`. Each task stores the interaction in SQLite and runs the cheap synchronous evaluators (Phase 7).

### `main.py`
- `lifespan` builds the application state once at startup and flushes traces at shutdown.
- A global exception handler turns unexpected errors into JSON `500` with the request id, and logs the stack trace, instead of leaking it to the client.

## 6. Commands

```bash
cd ~/Desktop/ai-eval-lab
./scripts/init_env.sh                 # creates .env with generated secrets (safe to re-run)
python3 -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
cd backend
uvicorn app.main:app --reload --port 8000
```

Without Docker, Langfuse is not running; the backend notices and runs with tracing
disabled (`"langfuse": "disabled"` in `/health`). That is fine for this phase.

## 7. How to verify

```bash
curl -s localhost:8000/health | python3 -m json.tool
# "status": "ok", "ollama": {"status": "ok", "version": "0.40.21"}

curl -s localhost:8000/api/models | python3 -m json.tool
# candidates with "installed": true, size, quantization, digest; evaluator gemma3:4b

curl -s localhost:8000/api/ask -H 'content-type: application/json' \
  -d '{"question":"What is the capital of Australia?","mode":"compare","models":["qwen2.5:3b","llama3.2:3b","mistral:7b"]}' \
  | python3 -m json.tool | less
```

In the response, each result has `status`, `latency_s`, `input_tokens`,
`output_tokens`, `tokens_per_second`, `finish_reason`, `model_digest`.

Now break it on purpose: `ollama stop mistral:7b` does not break it (Ollama reloads
on demand), but asking for a model you have not pulled does:

```bash
curl -s localhost:8000/api/ask -H 'content-type: application/json' \
  -d '{"question":"hi","mode":"single","models":["not-a-model:1b"]}'
# HTTP 200, but the result has "status": "error", "error_reason": "unavailable"
# (Ollama answered 404 "model not found"; the adapter maps that to ModelUnavailableError, no retry)
```

Run the test suite (uses a fake Ollama, so it is fast and needs no models):

```bash
pip install -r requirements-dev.txt
pytest -q
```

Interactive API docs: http://localhost:8000/docs

## 8. What Langfuse shows

Nothing yet if you run without Docker. From Phase 4 on, every `/api/ask` creates a
trace named `playground` with one span per model and a *generation* inside it.

## 9. What Prometheus / Grafana show

`http://localhost:8000/metrics` already exposes the raw counters, for example:

```
llm_requests_total{model="qwen2.5:3b",purpose="answer",status="success"} 1.0
llm_inference_duration_seconds_bucket{model="qwen2.5:3b",purpose="answer",le="5.0"} 1.0
```

Phase 8 explains them; Phase 9 charts them.

## 10. Trade-offs and limitations

- One process, in-memory semaphore: concurrency limits do not span several backend replicas. A production system would use a queue or a model server with its own admission control.
- `stream: false` is simpler to evaluate (you get the whole answer and exact token counts) but the user waits for the full answer. Streaming improves *perceived* latency, and makes "time to first token" the key metric.
- The adapter retries only failures that are likely transient. Retrying everything doubles load exactly when the model server is struggling.

## 11. Exercise

1. Add a second adapter class (for example `EchoAdapter` that returns the question reversed) implementing `ModelAdapter`, and wire it in `state.py` for a model name `echo`. Notice that nothing in evaluation, tracing or metrics changes.
2. Set `OLLAMA_TIMEOUT_SECONDS=2` in `.env`, restart, and ask `mistral:7b` a long question. Which `error_reason` do you get? Is it retried? Check the log line `model_call_failed`.
