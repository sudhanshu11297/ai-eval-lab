# Phase 4: Langfuse tracing

## 1. The problem

A user reports "the answer was wrong yesterday". Logs say a request happened. You
do not know which prompt version was used, what the model actually received, how
many tokens it consumed, how long each step took, or what the evaluators said.
LLM systems are pipelines of nondeterministic steps; without a per-request record
of every step, debugging is guesswork.

## 2. Why Langfuse

Langfuse is an open-source LLM observability platform built on OpenTelemetry. It
stores **traces** (one per request) made of nested **observations**, and lets you
attach **scores**, group traces by **session** and **user**, version **prompts**,
and run **dataset experiments**. We self-host it, so no data leaves your machine.

Prometheus (Phase 8) answers "how many / how fast, in aggregate". Langfuse answers
"what exactly happened in *this* request". You need both.

## 3. Vocabulary (learn these exactly)

| Term | Meaning in this lab |
|---|---|
| **Trace** | One end-to-end request: an Ask, a RAG query, one agent turn, one offline test case. |
| **Observation** | Any step inside a trace. Types we use: `span`, `generation`, `evaluator`, `retriever`, `agent`. |
| **Span** | A timed step with input/output, e.g. `model:qwen2.5:3b`, `online-evaluation`. |
| **Generation** | A span that is an LLM call: model, model parameters, prompt, token usage, cost. |
| **Session** | Groups traces: one multi-turn conversation, or all traces of one offline run (`run-<id>`). |
| **User ID** | Synthetic (`user-demo-001`, `eval-runner`, `concurrency-3`). Never a real email or name. |
| **Score** | A number/boolean/category attached to a trace or observation: every evaluator result and every 👍/👎. |
| **Prompt version** | Prompts stored in Langfuse (`qa-system` v1, v2…) with labels such as `production`; each generation is linked to the exact version it used. |
| **Dataset / experiment** | A versioned set of test cases; running a model over it creates a *dataset run* you can compare in the UI. |

## 4. Architecture

```
backend ──OTLP/HTTP──► langfuse-web :3000 ──► redis queue ──► langfuse-worker
                                                             │
                                  postgres (users, prompts) ◄┤
                                  clickhouse (traces, scores)◄┤
                                  minio (raw event blobs)    ◄┘
```

The SDK batches events in a background thread, so tracing adds almost no request
latency. `flush()` runs on shutdown so nothing is lost.

## 5. Files

```
backend/app/observability/tracing.py   Tracer: thin wrapper around the Langfuse SDK
backend/app/prompts.py                 local prompt registry + sync to Langfuse
backend/app/services/common.py         record_evals(): stores scores locally AND in Langfuse
docker-compose.yml                     langfuse-web, langfuse-worker, postgres, clickhouse, redis, minio
```

## 6. The code, function by function

`Tracer` (tracing.py) exists so the rest of the code never imports Langfuse
directly, and so the app still works when Langfuse is down (`_NoopObservation`).

- `trace(name, session_id, user_id, tags, metadata, version)`: uses the SDK's `propagate_attributes(...)` so session, user, tags and version apply to the trace and every child, then opens the root span with `start_as_current_observation`.
- `observation(name, as_type=...)`: a child of whatever is current (async context propagation does the nesting for you).
- `attach(trace_id, parent_observation_id, ...)`: adds a child to an *existing* trace later, from another task, through `trace_context`. Online evaluation uses it so judge results appear inside the original request's trace.
- `score(trace_id, observation_id, name, value, data_type, comment, metadata)`: `create_score`. Evaluator scores are NUMERIC with `metadata.method` = `deterministic` or `llm_judge`; human feedback is BOOLEAN `user_feedback`.
- `get_prompt(name, label="production", fallback=...)`: fetches from Langfuse with a cache; if Langfuse is unreachable, the local copy is used and the trace metadata says `prompt_source: local`.
- `trace_url(trace_id)`: builds the clickable link shown in the dashboard.

`ModelGateway.call` opens a **generation** with `model`, `model_parameters`,
`prompt` (links the version), `usage_details` (input/output tokens) and
`cost_details`. If the answer hit the token limit, the generation's level is
`WARNING` so it stands out.

`PromptManager.sync_to_langfuse()` runs in the background at startup (retries for
up to ~5 minutes while Langfuse boots) and creates `qa-system` v1 and v2,
`rag-system` and `agent-system` if they do not exist.

## 7. Commands

Langfuse runs in Docker (Phase 12 covers the whole stack). To start only it:

```bash
./scripts/init_env.sh            # generates the keys and passwords in .env
docker compose up -d langfuse-web langfuse-worker
docker compose ps                # wait until langfuse-web is "healthy" (1-3 min first time)
```

Log in at http://localhost:3000 with `LANGFUSE_INIT_USER_EMAIL` /
`LANGFUSE_INIT_USER_PASSWORD` from your `.env`. The organisation, project and API
keys are created automatically (headless init), and the backend uses the same keys.

Running the backend outside Docker? Keep `LANGFUSE_BASE_URL=http://localhost:3000`
in `.env`. Inside Docker the backend uses `http://langfuse-web:3000`.

## 8. How to verify

```bash
curl -s localhost:8000/health        # "langfuse": "enabled" (keys configured)
docker compose logs backend | grep langfuse_prompts_synced   # prompts were pushed to Langfuse
curl -s localhost:8000/api/ask -H 'content-type: application/json' \
  -d '{"question":"Why is the sky blue?","mode":"compare","models":["qwen2.5:3b","llama3.2:3b","mistral:7b"],"session_id":"sess-demo-1","user_id":"user-demo-042"}' \
  | python3 -c "import json,sys; print(json.load(sys.stdin)['trace_url'])"
```

Open the printed URL.

## 9. What you should see in Langfuse

- **Tracing → Traces**: a `playground` trace tagged `playground`, `mode:compare`, version `qa-system@v2`.
- Inside: three `model:*` spans running in parallel (timeline view), each with a `answer:*` generation showing the system prompt, the question, the answer, tokens, latency and an estimated cost.
- `eval:*` evaluator observations, then (seconds later) an `online-evaluation` span with judge calls (`judge:relevance`, `judge:claims`…), each itself a generation of `gemma3:4b`.
- **Scores** tab of the trace: `non_empty`, `expected_behavior`, `relevance`, `response_quality`… with comments explaining the score.
- **Sessions**: `sess-demo-1` groups your traces. **Users**: `user-demo-042`.
- **Prompts**: `qa-system` with two versions; v2 carries the `production` label. Click a version to see the generations that used it.

## 10. What Prometheus / Grafana show

Nothing new; tracing and metrics are separate pipelines. That separation is
deliberate: if Langfuse is down, metrics and the app keep working. Export errors
are logged by the SDK in the background; requests still succeed.

## 11. Trade-offs and limitations

- Traces contain full prompts and answers. In production that is personal data: mask it (the SDK supports a `mask` function), restrict access and set retention.
- Traces are sampled in high-traffic systems; here we keep 100% because volume is tiny.
- Self-hosted Langfuse is six containers and ~2-3 GB RAM. On an 8 GB Mac running 3B-7B models, this is the tightest resource; close other apps.

## 12. Exercise

1. In Langfuse, change the `production` label of `qa-system` from v2 to v1. Ask the same question again (the SDK caches prompts for 60 s). Compare the two traces: the generation now links to v1, and the trace version says `qa-system@v1`.
2. Filter traces by tag `mode:compare`, then by user `user-demo-042`. Why do we never put a real email in `user_id`?
