// Typed client for the FastAPI backend. All dashboard numbers come from these
// endpoints; nothing in the UI is hard-coded or simulated.

export type EvalRow = {
  evaluator: string
  method: 'deterministic' | 'llm_judge' | 'human'
  score: number | null
  passed: boolean | number | null
  threshold?: number
  higher_is_better?: number | boolean
  explanation?: string
  evidence?: unknown
  error?: string | null
  interaction_id?: string
  case_id?: string
  mode?: string
}

export type ModelResult = {
  interaction_id: string
  model: string
  model_digest: string | null
  response: string | null
  status: 'success' | 'error'
  error: string | null
  error_reason: string | null
  latency_s: number
  input_tokens: number
  output_tokens: number
  total_tokens: number
  tokens_per_second: number | null
  finish_reason: string | null
  cost_usd: number | null
  sync_evaluations: EvalRow[]
  online_evaluation: string
}

export type AskResponse = {
  trace_id: string
  trace_url: string | null
  session_id: string
  user_id: string
  prompt_version: string
  mode: string
  results: ModelResult[]
}

export type EvaluatorAgg = { avg_score: number | null; pass_rate: number | null; n: number; errors: number; method: string }

export type ModelAgg = {
  requests: number
  errors: number
  error_rate: number | null
  avg_latency_s: number | null
  p50_latency_s: number | null
  p95_latency_s: number | null
  p99_latency_s: number | null
  input_tokens: number
  output_tokens: number
  total_tokens: number
  avg_tokens_per_request: number | null
  estimated_cost_usd: number | null
  hallucination_rate: number | null
  evaluators: Record<string, EvaluatorAgg>
  avg_retrieval_latency_s?: number | null
  p95_retrieval_latency_s?: number | null
  avg_generation_latency_s?: number | null
  pass_rate_by_category?: Record<string, number>
  possible_context_loss_turns?: number
}

export type Run = {
  id: string
  created_at: string
  finished_at: string | null
  name: string
  kind: 'offline' | 'rag' | 'agent'
  dataset: string
  models: string[]
  prompt_version: string
  status: 'running' | 'completed' | 'failed'
  progress: { done: number; total: number }
  summary: { models: Record<string, ModelAgg>; wall_clock_s?: number } | null
  config: Record<string, unknown>
  is_baseline: number
  error: string | null
}

export type RunItem = {
  id: string
  model: string
  question: string
  response: string | null
  latency_s: number
  total_tokens: number
  status: string
  error: string | null
  trace_id: string
  trace_url: string | null
  metadata: Record<string, unknown>
  evaluations: EvalRow[]
}

export type ModelInfo = {
  name: string
  role: string
  installed: boolean
  size_gb: number | null
  digest: string | null
  family: string | null
  parameter_size: string | null
  quantization: string | null
  loaded: boolean
  gpu_share: number | null
}

export type ModelsResponse = {
  candidates: ModelInfo[]
  evaluator: ModelInfo
  embedding: ModelInfo
  error: string | null
  thresholds: Record<string, number>
  chaos: Record<string, { mode: string; delay_s: number; probability: number }>
}

export type Overview = {
  window_minutes: number
  total_requests: number
  total_errors: number
  models: Record<string, ModelAgg>
  timeseries: { minute: string; model: string; requests: number; avg_latency_s: number; errors: number; tokens: number }[]
  recent_errors: { created_at: string; model: string; source: string; error: string; trace_id: string }[]
  online_eval: { queue_depth: number; processed: number }
  human_feedback: { count: number; positive_rate: number | null }
  ollama: { status: string; version?: string; error?: string }
  langfuse: string
}

export type Chunk = { id: string; source: string; heading: string; text: string; distance: number; rank: number }

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
  })
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail ?? body)
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, `${res.status}: ${detail}`)
  }
  return res.json() as Promise<T>
}

const post = <T,>(path: string, body: unknown) => request<T>(path, { method: 'POST', body: JSON.stringify(body) })

export const api = {
  health: () => request<{ status: string; ollama: { status: string; version?: string }; langfuse: string }>('/health'),
  models: () => request<ModelsResponse>('/api/models'),
  links: () => request<Record<string, string | null>>('/api/observability/links'),
  overview: (windowMinutes: number) => request<Overview>(`/api/stats/overview?window_minutes=${windowMinutes}`),
  ask: (body: Record<string, unknown>) => post<AskResponse>('/api/ask', body),
  interaction: (id: string) => request<{ evaluations: EvalRow[] } & Record<string, unknown>>(`/api/interactions/${id}`),
  feedback: (body: { trace_id: string; interaction_id?: string; value: 0 | 1; comment?: string }) => post('/api/feedback', body),
  datasets: () => request<{ name: string; description: string; size: number; categories: Record<string, number> }[]>('/api/datasets'),
  runs: (kind?: string) => request<Run[]>(`/api/evaluations/runs${kind ? `?kind=${kind}` : ''}`),
  run: (id: string) => request<Run & { items: RunItem[] }>(`/api/evaluations/runs/${id}`),
  startRun: (body: Record<string, unknown>) => post<{ run_id: string }>('/api/evaluations/runs', body),
  setBaseline: (id: string) => post(`/api/evaluations/runs/${id}/baseline`, {}),
  compare: (baseline: string, candidate: string) => request<RegressionReport>(`/api/evaluations/compare?baseline=${baseline}&candidate=${candidate}`),
  ragStats: () => request<{ chunks: number; embedding_model: string }>('/api/rag/stats'),
  ragIngest: () => post<{ documents: number; chunks: number; seconds: number }>('/api/rag/ingest', {}),
  ragQuery: (body: Record<string, unknown>) =>
    post<{ trace_id: string; trace_url: string | null; answer: string | null; error: string | null; chunks: Chunk[]; retrieval_latency_s: number; generation_latency_s: number; evaluations: EvalRow[] }>('/api/rag/query', body),
  ragEval: (body: Record<string, unknown>) => post<{ run_id: string }>('/api/rag/evaluations', body),
  agentChat: (body: Record<string, unknown>) =>
    post<{ session_id: string; turn: number; reply: string | null; error: string | null; trace_id: string; trace_url: string | null; latency_s: number; history_truncated: boolean; possible_context_loss: boolean }>('/api/agent/chat', body),
  conversations: () => request<{ session_id: string; model: string; started_at: string; last_at: string; turns: number }[]>('/api/agent/conversations'),
  conversation: (id: string) =>
    request<{ session_id: string; turns: { role: string; content: string; trace_id: string; turn: number }[]; interactions: { id: string; trace_id: string; latency_s: number; metadata: Record<string, unknown> }[]; evaluations: EvalRow[] }>(`/api/agent/conversations/${id}`),
  agentEval: (body: Record<string, unknown>) => post<{ run_id: string }>('/api/agent/evaluations', body),
  chaos: () => request<Record<string, { mode: string; delay_s: number }>>('/api/chaos'),
  setChaos: (body: { model: string; mode: string; delay_s?: number; probability?: number }) => post('/api/chaos', body),
}

export type RegressionReport = {
  baseline: { id: string; name: string; prompt_version: string }
  candidate: { id: string; name: string; prompt_version: string }
  verdict: 'PASS' | 'FAIL'
  regressions: RegressionCheck[]
  checks: RegressionCheck[]
  case_flips: { model: string; case_id: string; evaluator: string }[]
  tolerances: Record<string, number>
}
export type RegressionCheck = { model: string; metric: string; baseline: number; candidate: number; delta: number; regressed: boolean }
