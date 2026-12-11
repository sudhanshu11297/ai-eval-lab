import { useEffect, useState } from 'react'
import { api, type EvalRow } from '../api'
import { Card, ErrorBox, EvalTable, fmt, Loading, Progress, TraceLink, useModelOrder, usePoll } from '../components'

type Msg = { role: 'user' | 'assistant'; content: string; trace_url?: string | null; trace_id?: string; flags?: string[] }

/** Multi-turn: chat with the agent and inspect conversational traces and evaluations. */
export default function MultiTurn() {
  const order = useModelOrder()
  return (
    <div className="stack">
      <div>
        <h1>Multi-Turn Evaluation</h1>
        <p className="page-sub">
          Each turn is one Langfuse trace; all turns share a session id, so Langfuse's Sessions view replays the conversation.
          The evaluation run checks recall of earlier facts, handling of corrections, and clarifying questions for ambiguous follow-ups.
        </p>
      </div>
      <div className="grid cols-2">
        <Chat models={order} />
        <Conversations />
      </div>
      <AgentRuns models={order} />
    </div>
  )
}

function Chat({ models }: { models: string[] }) {
  const [model, setModel] = useState('')
  const [session, setSession] = useState<string | null>(null)
  const [msgs, setMsgs] = useState<Msg[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<unknown>(null)
  useEffect(() => { if (!model && models.length) setModel(models[0]) }, [models, model])

  async function send() {
    const text = input.trim()
    if (!text) return
    setBusy(true); setErr(null); setInput('')
    setMsgs((m) => [...m, { role: 'user', content: text }])
    try {
      const r = await api.agentChat({ session_id: session, model, message: text })
      setSession(r.session_id)
      const flags = [r.history_truncated ? 'history truncated' : '', r.possible_context_loss ? 'possible context loss' : ''].filter(Boolean)
      setMsgs((m) => [...m, { role: 'assistant', content: r.reply ?? `ERROR: ${r.error}`, trace_url: r.trace_url, trace_id: r.trace_id, flags }])
    } catch (e) { setErr(e) } finally { setBusy(false) }
  }
  return (
    <Card title="Chat with the agent" actions={
      <div className="row">
        <select value={model} onChange={(e) => setModel(e.target.value)} disabled={!!session}>{models.map((m) => <option key={m}>{m}</option>)}</select>
        <button onClick={() => { setSession(null); setMsgs([]) }}>New conversation</button>
      </div>
    }>
      <div className="stack" style={{ gap: 8, minHeight: 260, maxHeight: 460, overflowY: 'auto', marginBottom: 10 }}>
        {msgs.length === 0 && <div className="muted small">Try: "My name is Priya and I work in Bengaluru." then "Where do I work?"</div>}
        {msgs.map((m, i) => (
          <div key={i} className={`chat-bubble chat-${m.role}`}>
            {m.content}
            {m.role === 'assistant' && (
              <div className="row small muted" style={{ marginTop: 6 }}>
                <TraceLink url={m.trace_url} traceId={m.trace_id} />
                {m.flags?.map((f) => <span key={f} className="badge warn">⚠ {f}</span>)}
              </div>
            )}
          </div>
        ))}
      </div>
      <div className="row">
        <input style={{ flex: 1 }} value={input} onChange={(e) => setInput(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && !busy && send()} placeholder="Message…" />
        <button className="primary" onClick={send} disabled={busy}>{busy ? '…' : 'Send'}</button>
      </div>
      {session && <div className="muted small" style={{ marginTop: 6 }}>session <code>{session}</code></div>}
      <ErrorBox error={err} />
    </Card>
  )
}

function Conversations() {
  const { data } = usePoll(() => api.conversations(), 8000)
  const [open, setOpen] = useState<string | null>(null)
  const [detail, setDetail] = useState<{ turns: { role: string; content: string; trace_id: string }[]; evaluations: EvalRow[] } | null>(null)
  useEffect(() => { if (open) api.conversation(open).then(setDetail) }, [open])
  return (
    <Card title="Conversation traces">
      {!data ? <Loading /> : data.length === 0 ? <div className="muted">No conversations yet.</div> : (
        <table>
          <thead><tr><th>Session</th><th>Model</th><th className="num">Turns</th><th>Last</th></tr></thead>
          <tbody>
            {data.slice(0, 12).map((c) => (
              <tr key={c.session_id} className="clickable" onClick={() => setOpen(c.session_id)}>
                <td><code>{c.session_id.slice(0, 28)}</code></td><td>{c.model}</td><td className="num">{c.turns}</td><td className="small">{fmt.time(c.last_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {open && detail && (
        <div className="stack" style={{ gap: 8, marginTop: 12 }}>
          <h3>Transcript</h3>
          {detail.turns.map((t, i) => <div key={i} className={`chat-bubble chat-${t.role}`}>{t.content}</div>)}
          {detail.evaluations.length > 0 && (<><h3>Turn evaluations</h3><EvalTable rows={detail.evaluations} /></>)}
        </div>
      )}
    </Card>
  )
}

function AgentRuns({ models }: { models: string[] }) {
  const { data: runs } = usePoll(() => api.runs('agent'), 4000)
  const [chosen, setChosen] = useState<string[]>([])
  const [err, setErr] = useState<unknown>(null)
  useEffect(() => { if (!chosen.length && models.length) setChosen(models) }, [models, chosen.length])
  const latest = runs?.[0]
  const summary = latest?.summary?.models ?? {}
  const cats = [...new Set(Object.values(summary).flatMap((s) => Object.keys(s.pass_rate_by_category ?? {})))]
  return (
    <Card title="Multi-turn evaluation run (multiturn-v1, 8 conversations)">
      <div className="row">
        {models.map((m) => (
          <label key={m} className="check"><input type="checkbox" checked={chosen.includes(m)} onChange={(e) => setChosen(e.target.checked ? [...chosen, m] : chosen.filter((x) => x !== m))} /> {m}</label>
        ))}
        <button className="primary" disabled={!chosen.length} onClick={() => api.agentEval({ models: chosen }).catch(setErr)}>Start evaluation</button>
      </div>
      <ErrorBox error={err} />
      {latest && (
        <div className="stack" style={{ marginTop: 12 }}>
          <div className="small muted">Latest: {fmt.time(latest.created_at)}</div>
          {latest.status === 'running' && <Progress {...latest.progress} />}
          {Object.keys(summary).length > 0 && (
            <table>
              <thead><tr><th>Model</th><th className="num">Context retention</th><th className="num">Correctness</th><th className="num">Expected behaviour</th>{cats.map((c) => <th key={c} className="num">{c}</th>)}<th className="num">Context-loss turns</th><th className="num">Avg latency</th></tr></thead>
              <tbody>
                {Object.entries(summary).map(([m, s]) => (
                  <tr key={m}>
                    <td>{m}</td>
                    <td className="num">{fmt.score(s.evaluators.context_retention?.avg_score)}</td>
                    <td className="num">{fmt.score(s.evaluators.correctness?.avg_score)}</td>
                    <td className="num">{fmt.pct(s.evaluators.expected_behavior?.pass_rate, 0)}</td>
                    {cats.map((c) => <td key={c} className="num">{fmt.pct(s.pass_rate_by_category?.[c], 0)}</td>)}
                    <td className="num">{s.possible_context_loss_turns ?? 0}</td>
                    <td className="num">{fmt.s(s.avg_latency_s)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <p className="muted small">Category columns are pass rates over all checks in that category's conversations. Context retention is an LLM-judge score.</p>
        </div>
      )}
    </Card>
  )
}
