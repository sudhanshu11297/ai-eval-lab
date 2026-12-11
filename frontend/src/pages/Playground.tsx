import { useEffect, useState } from 'react'
import { api, type AskResponse, type EvalRow, type ModelResult } from '../api'
import { Card, ErrorBox, EvalTable, fmt, modelColor, PassBadge, TraceLink, useModelOrder } from '../components'

type Mode = 'all' | 'single' | 'compare'

/** Playground: one question, up to three models, with sync + async evaluation results. */
export default function Playground() {
  const order = useModelOrder()
  const [question, setQuestion] = useState('What is the difference between a Prometheus histogram and a summary?')
  const [mode, setMode] = useState<Mode>('compare')
  const [single, setSingle] = useState('')
  const [context, setContext] = useState('')
  const [expected, setExpected] = useState('')
  const [promptVersion, setPromptVersion] = useState('')
  const [onlineEval, setOnlineEval] = useState(true)
  const [keepSession, setKeepSession] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>(null)
  const [resp, setResp] = useState<AskResponse | null>(null)

  useEffect(() => { if (!single && order.length) setSingle(order[0]) }, [order, single])

  async function submit() {
    setBusy(true); setError(null)
    try {
      const r = await api.ask({
        question,
        mode,
        models: mode === 'single' ? [single] : undefined,
        context: context.trim() ? context.split(/\n\s*\n/).map((s) => s.trim()).filter(Boolean) : undefined,
        expected_answer: expected.trim() || undefined,
        prompt_version: promptVersion ? Number(promptVersion) : undefined,
        online_eval: onlineEval,
        session_id: keepSession && resp ? resp.session_id : undefined,
      })
      setResp(r)
    } catch (e) { setError(e) } finally { setBusy(false) }
  }

  return (
    <div className="stack">
      <div>
        <h1>Playground</h1>
        <p className="page-sub">
          Ask one question and compare models. Cheap deterministic checks run before the answer returns (synchronous); LLM-judge
          evaluations run afterwards in the background (asynchronous) and appear below as they finish.
        </p>
      </div>
      <Card>
        <div className="stack" style={{ gap: 12 }}>
          <textarea rows={3} value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="Ask a question…" />
          <div className="row">
            <div className="seg">
              {(['compare', 'all', 'single'] as Mode[]).map((m) => (
                <button key={m} className={mode === m ? 'on' : ''} onClick={() => setMode(m)}>
                  {m === 'compare' ? 'Compare side by side' : m === 'all' ? 'All models' : 'One model'}
                </button>
              ))}
            </div>
            {mode === 'single' && (
              <select value={single} onChange={(e) => setSingle(e.target.value)}>
                {order.map((m) => <option key={m}>{m}</option>)}
              </select>
            )}
            <select value={promptVersion} onChange={(e) => setPromptVersion(e.target.value)} title="Prompt version (qa-system)">
              <option value="">Prompt: production label</option>
              <option value="1">Prompt: qa-system v1 (plain)</option>
              <option value="2">Prompt: qa-system v2 (grounded)</option>
            </select>
            <label className="check"><input type="checkbox" checked={onlineEval} onChange={(e) => setOnlineEval(e.target.checked)} /> async LLM-judge evaluation</label>
            <label className="check" title="Reuse the session id so Langfuse groups these traces"><input type="checkbox" checked={keepSession} onChange={(e) => setKeepSession(e.target.checked)} /> same session</label>
            <div className="spacer" />
            <button className="primary" onClick={submit} disabled={busy || !question.trim()}>{busy ? 'Running…' : 'Run'}</button>
          </div>
          <details>
            <summary>Optional: context and expected answer (enables faithfulness, hallucination and correctness evaluators)</summary>
            <div className="grid cols-2" style={{ marginTop: 8 }}>
              <textarea rows={4} value={context} onChange={(e) => setContext(e.target.value)} placeholder="Reference context. Separate passages with a blank line." />
              <textarea rows={4} value={expected} onChange={(e) => setExpected(e.target.value)} placeholder="Expected answer" />
            </div>
          </details>
        </div>
      </Card>
      <ErrorBox error={error} />
      {resp && (
        <>
          <div className="row small muted">
            <span>Trace <code>{resp.trace_id}</code></span>
            <TraceLink url={resp.trace_url} traceId={resp.trace_id} />
            <span>Session <code>{resp.session_id}</code></span>
            <span>User <code>{resp.user_id}</code> (synthetic)</span>
            <span>Prompt <code>{resp.prompt_version}</code></span>
          </div>
          <div className={`grid ${mode === 'compare' ? `cols-${Math.min(resp.results.length, 3)}` : ''}`}>
            {resp.results.map((r) => <ResultCard key={r.interaction_id} r={r} traceId={resp.trace_id} color={modelColor(r.model, order)} />)}
          </div>
        </>
      )}
    </div>
  )
}

function ResultCard({ r, traceId, color }: { r: ModelResult; traceId: string; color: string }) {
  const [online, setOnline] = useState<EvalRow[]>([])
  const [fb, setFb] = useState<0 | 1 | null>(null)

  // Poll for the asynchronous evaluation results (they land minutes or seconds later).
  useEffect(() => {
    if (r.online_evaluation !== 'queued') return
    let alive = true
    let tries = 0
    const id = setInterval(async () => {
      tries++
      try {
        const d = await api.interaction(r.interaction_id)
        const rows = d.evaluations.filter((e) => e.mode === 'online' && e.method === 'llm_judge')
        if (alive) setOnline(rows)
        if (rows.length >= 2 || tries > 60) clearInterval(id)
      } catch { /* keep polling */ }
    }, 3000)
    return () => { alive = false; clearInterval(id) }
  }, [r.interaction_id, r.online_evaluation])

  async function rate(v: 0 | 1) {
    await api.feedback({ trace_id: traceId, interaction_id: r.interaction_id, value: v })
    setFb(v)
  }

  return (
    <Card title={r.model} actions={<span className="swatch" style={{ background: color, width: 14, height: 14 }} />}>
      <div className="stack" style={{ gap: 10 }}>
        {r.status === 'error' ? (
          <div className="error-box"><b>{r.error_reason}</b>: {r.error}</div>
        ) : (
          <div className="response">{r.response}</div>
        )}
        <div className="row small muted">
          <span>⏱ {fmt.s(r.latency_s)}</span>
          <span>in {r.input_tokens} / out {r.output_tokens} / total {r.total_tokens} tok</span>
          <span>{r.tokens_per_second ? `${r.tokens_per_second} tok/s` : ''}</span>
          <span>cost {fmt.usd(r.cost_usd)}</span>
          {r.finish_reason === 'length' && <span className="badge warn">⚠ truncated (max tokens)</span>}
          {r.model_digest && <span title="model digest">#{r.model_digest}</span>}
        </div>
        {r.status === 'success' && (
          <>
            <h3>Synchronous checks</h3>
            <div className="row">
              {r.sync_evaluations.map((e) => (
                <span key={e.evaluator} className="row small" style={{ gap: 4 }}>{e.evaluator} <PassBadge passed={e.passed} /></span>
              ))}
            </div>
            <h3>Asynchronous LLM-judge evaluation · {r.online_evaluation}</h3>
            {r.online_evaluation === 'queued' && online.length === 0 ? (
              <div className="muted small">Waiting for the judge model…</div>
            ) : (
              <EvalTable rows={online} />
            )}
            <div className="row">
              <span className="muted small">Your rating (human feedback):</span>
              <button onClick={() => rate(1)} disabled={fb !== null}>👍</button>
              <button onClick={() => rate(0)} disabled={fb !== null}>👎</button>
              {fb !== null && <span className="muted small">Recorded as a Langfuse score</span>}
            </div>
          </>
        )}
      </div>
    </Card>
  )
}
