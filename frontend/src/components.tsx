import { useEffect, useState, type ReactNode } from 'react'
import { api, type EvalRow } from './api'

// Categorical colours (dataviz reference palette, dark steps), assigned in a FIXED
// order to models as configured, so a model keeps its colour on every page.
const SERIES = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263']
let modelOrder: string[] = []

export function useModelOrder(): string[] {
  const [order, setOrder] = useState<string[]>(modelOrder)
  useEffect(() => {
    if (modelOrder.length) return
    api.models().then((m) => {
      modelOrder = m.candidates.map((c) => c.name)
      setOrder(modelOrder)
    }).catch(() => undefined)
  }, [])
  return order
}

export function modelColor(model: string, order: string[]): string {
  const base = model.split(' | ')[0]
  const i = order.indexOf(base)
  return SERIES[(i >= 0 ? i : order.length + (hash(base) % 4)) % SERIES.length]
}

function hash(s: string): number {
  let h = 0
  for (const c of s) h = (h * 31 + c.charCodeAt(0)) >>> 0
  return h
}

export function Card({ title, children, actions }: { title?: string; children: ReactNode; actions?: ReactNode }) {
  return (
    <div className="card">
      {(title || actions) && (
        <div className="row" style={{ marginBottom: 12 }}>
          {title && <h2 style={{ margin: 0 }}>{title}</h2>}
          <div className="spacer" />
          {actions}
        </div>
      )}
      {children}
    </div>
  )
}

export function Stat({ label, value, note }: { label: string; value: ReactNode; note?: ReactNode }) {
  return (
    <div className="card">
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      {note && <div className="stat-note">{note}</div>}
    </div>
  )
}

export const fmt = {
  pct: (v: number | null | undefined, d = 1) => (v == null ? '–' : `${(v * 100).toFixed(d)}%`),
  s: (v: number | null | undefined, d = 2) => (v == null ? '–' : `${v.toFixed(d)} s`),
  num: (v: number | null | undefined, d = 0) => (v == null ? '–' : v.toLocaleString(undefined, { maximumFractionDigits: d })),
  score: (v: number | null | undefined) => (v == null ? '–' : v.toFixed(2)),
  usd: (v: number | null | undefined) => (v == null ? 'unknown' : `$${v < 0.01 ? v.toFixed(6) : v.toFixed(4)}`),
  time: (iso: string) => new Date(iso).toLocaleString(),
}

/** Pass/fail always carries an icon + word, never colour alone. */
export function PassBadge({ passed, error }: { passed: boolean | number | null | undefined; error?: string | null }) {
  if (error) return <span className="badge warn" title={error}>⚠ error</span>
  if (passed == null) return <span className="badge">n/a</span>
  return passed ? <span className="badge good">✓ pass</span> : <span className="badge bad">✗ fail</span>
}

export function MethodBadge({ method }: { method: string }) {
  const label = method === 'llm_judge' ? 'LLM judge' : method === 'deterministic' ? 'deterministic' : 'human'
  const title =
    method === 'llm_judge'
      ? 'Scored by another LLM. An automated judgment, not ground truth.'
      : method === 'deterministic'
        ? 'Computed by code: repeatable and explainable.'
        : 'A human rating.'
  return <span className={`badge method-${method}`} title={title}>{label}</span>
}

export function TraceLink({ url, traceId }: { url?: string | null; traceId?: string | null }) {
  if (url) return <a href={url} target="_blank" rel="noreferrer">Open trace ↗</a>
  if (traceId) return <span className="muted small" title="Langfuse is not configured">trace {traceId.slice(0, 8)}…</span>
  return null
}

export function ErrorBox({ error }: { error: unknown }) {
  if (!error) return null
  return <div className="error-box">{error instanceof Error ? error.message : String(error)}</div>
}

export function Loading({ label = 'Loading…' }: { label?: string }) {
  return <div className="muted">{label}</div>
}

export function Progress({ done, total }: { done: number; total: number }) {
  const pct = total ? Math.round((done / total) * 100) : 0
  return (
    <div>
      <div className="progress"><div style={{ width: `${pct}%` }} /></div>
      <div className="muted small" style={{ marginTop: 4 }}>{done} / {total} ({pct}%)</div>
    </div>
  )
}

/** Evaluator results with method, score, pass/fail, explanation and evidence. */
export function EvalTable({ rows, compact = false }: { rows: EvalRow[]; compact?: boolean }) {
  if (!rows.length) return <div className="muted small">No evaluations yet.</div>
  return (
    <table>
      <thead>
        <tr>
          <th>Evaluator</th>
          <th>Method</th>
          <th className="num">Score</th>
          <th>Result</th>
          {!compact && <th>Explanation / evidence</th>}
        </tr>
      </thead>
      <tbody>
        {rows.map((r, i) => (
          <tr key={`${r.evaluator}-${i}`}>
            <td>
              {r.evaluator}
              {(r.higher_is_better === 0 || r.higher_is_better === false) && <div className="muted small">lower is better</div>}
            </td>
            <td><MethodBadge method={r.method} /></td>
            <td className="num">{fmt.score(r.score)}</td>
            <td><PassBadge passed={r.passed} error={r.error} /></td>
            {!compact && (
              <td>
                <div>{r.error ?? r.explanation}</div>
                {r.evidence != null && JSON.stringify(r.evidence) !== '{}' && (
                  <details>
                    <summary className="small">evidence</summary>
                    <pre>{JSON.stringify(r.evidence, null, 2)}</pre>
                  </details>
                )}
              </td>
            )}
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export function usePoll<T>(fn: () => Promise<T>, intervalMs: number, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<unknown>(null)
  useEffect(() => {
    let alive = true
    const tick = () =>
      fn()
        .then((d) => { if (alive) { setData(d); setError(null) } })
        .catch((e) => { if (alive) setError(e) })
    tick()
    const id = setInterval(tick, intervalMs)
    return () => { alive = false; clearInterval(id) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)
  return { data, error }
}

export function ChartTooltip({ active, payload, label, unit = '' }: { active?: boolean; payload?: { name: string; value: number; color: string }[]; label?: string; unit?: string }) {
  if (!active || !payload?.length) return null
  return (
    <div className="chart-tooltip">
      <div className="muted" style={{ marginBottom: 4 }}>{label}</div>
      {payload.map((p) => (
        <div key={p.name}>
          <span className="swatch" style={{ background: p.color }} />
          {p.name}: <b>{typeof p.value === 'number' ? p.value.toFixed(3).replace(/\.?0+$/, '') : p.value}{unit}</b>
        </div>
      ))}
    </div>
  )
}
