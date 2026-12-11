# Phase 3: React multi-model playground

## 1. The problem

Evaluating models from `curl` output does not scale past a few questions. People
(engineers, PMs, domain experts) need to put the same prompt to several models,
see the answers side by side with latency and token counts, and give feedback.
That feedback is the raw material for human evaluation (Phase 7).

## 2. Why each piece exists

| Piece | Why |
|---|---|
| **Vite + React + TypeScript** | Fast dev server, typed API client: a renamed backend field becomes a compile error, not a blank chart. |
| **react-router** | Seven pages (Overview, Playground, Evaluation, Comparison, RAG, Multi-turn, Observability) with real URLs. |
| **Recharts** | Declarative charts fed directly by backend JSON. Every chart in this app is computed from real API responses; there is no mock data anywhere in `src/`. |
| **nginx (Docker)** | Serves the built app and proxies `/api` to the backend so the browser sees one origin (no CORS problems). |

## 3. Architecture

```
Browser ──► :5173 (vite dev)  or  :8080 (nginx in Docker)
               │  /api/*, /health  (proxied)
               ▼
           backend :8000
```

`src/api.ts` is the only file that calls `fetch`. Pages call typed functions such
as `api.ask(...)`, `api.runs()`, `api.compare(...)`.

## 4. Folder structure

```
frontend/
├── index.html
├── vite.config.ts          dev proxy /api → :8000
├── nginx.conf              production proxy /api → backend:8000
├── Dockerfile              node build → nginx
└── src/
    ├── main.tsx            router
    ├── App.tsx             sidebar layout
    ├── api.ts              typed API client + types
    ├── components.tsx      Card, Stat, PassBadge, MethodBadge, EvalTable, TraceLink, usePoll…
    ├── theme.css           dark theme, colour tokens
    └── pages/
        ├── Overview.tsx        live totals from /api/stats/overview
        ├── Playground.tsx      ask 1 or 3 models, evals, feedback
        ├── Evaluation.tsx      start offline runs, run detail, baseline, regression
        ├── Comparison.tsx      model-vs-model charts from a finished run
        ├── Rag.tsx             RAG query + top-K evaluation
        ├── MultiTurn.tsx       agent chat + conversation evaluation
        └── Observability.tsx   links to Langfuse/Grafana/Prometheus, PromQL, chaos controls
```

## 5. The code, function by function

- `api.ts` `request<T>()`: wraps `fetch`, throws an `ApiError` carrying the backend's `detail` message, so pages can show *why* something failed.
- `components.tsx`
  - `useModelOrder()` + `modelColor()`: each model keeps the **same colour on every page**, assigned by its position in `CANDIDATE_MODELS`, not by rank in a chart. If you filter out one model, the others do not change colour.
  - `PassBadge`: pass/fail always shows an icon **and** a word, never colour alone (colour-blind readers).
  - `MethodBadge`: labels every score `deterministic`, `llm_judge` or `human`. A judge score must never look like ground truth.
  - `usePoll(fn, ms, active)`: polls while a background job runs (offline runs, online evals).
  - `TraceLink`: opens the exact Langfuse trace for an answer.
- `Playground.tsx`: sends `mode: "single"` or `"compare"`; shows each answer with latency, tokens, tokens/s, finish reason, cost estimate, sync evaluator results, and then polls `/api/interactions/{id}` until the asynchronous judge results arrive. 👍/👎 posts to `/api/feedback`.

## 6. Commands

Development (hot reload), with the backend from Phase 2 running:

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173
```

Production build check:

```bash
npm run build        # runs tsc -b then vite build; fails on any type error
```

In Docker (Phase 12) the same app is served on http://localhost:8080.

## 7. How to verify

1. Open the Playground, choose **Compare all**, ask "What is the capital of Australia?".
2. Three cards appear, one per model, each with latency and tokens.
3. Under each answer the sync checks (non_empty, expected_behavior…) show immediately; the judge scores (relevance, response_quality…) appear a few seconds later marked `llm_judge`.
4. Press 👍 on one answer. Reload: the feedback is persisted.
5. Stop the backend and press Ask: an error box shows the failure instead of a blank page.

## 8. What Langfuse shows

Each Ask creates one trace (`playground`). The 👍/👎 becomes a **BOOLEAN score named
`user_feedback`** on that trace, next to the automated scores. The "Trace" link on
each card opens it.

## 9. What Prometheus / Grafana show

Each Ask increments `http_requests_total{route="/api/ask"}` and one
`llm_requests_total{purpose="answer"}` per model. The Overview page also shows live
counters, but these come from the backend's SQLite store, not from Prometheus.

## 10. Trade-offs and limitations

- The UI polls instead of using WebSockets: simpler, and good enough for a lab.
- The Overview page is computed from stored interactions; Grafana is computed from Prometheus counters. They can differ slightly (Prometheus resets on backend restart unless you look at `increase()`), which is itself a useful lesson about different sources of truth.

## 11. Exercise

Ask the three models "Is 9.11 bigger than 9.9?". Compare answers and token counts.
Give 👍/👎. Then open the trace and find your `user_feedback` score. Which model
was fastest? Was the fastest also the right one?
