import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, type Chunk, type EvalRow } from '../api'
import { Card, ChartTooltip, ErrorBox, EvalTable, fmt, Loading, Progress, TraceLink, useModelOrder, usePoll } from '../components'

/** RAG evaluation: inspect retrieved chunks and compare retrieval quality across top-K values. */
export default function Rag() {
  const order = useModelOrder()
  const [stats, setStats] = useState<{ chunks: number; embedding_model: string } | null>(null)
  const [ingesting, setIngesting] = useState(false)
  const [err, setErr] = useState<unknown>(null)
  const refresh = () => api.ragStats().then(setStats).catch(setErr)
  useEffect(() => { refresh() }, [])

  async function ingest() {
    setIngesting(true); setErr(null)
    try { await api.ragIngest(); await refresh() } catch (e) { setErr(e) } finally { setIngesting(false) }
  }

  return (
    <div className="stack">
      <div>
        <h1>RAG Evaluation</h1>
        <p className="page-sub">
          Docs about a fictional database (NimbusDB) are chunked, embedded and stored in Chroma. Retrieval and generation are
          scored separately: low recall means the retriever failed; high recall with low faithfulness means the generator did.
        </p>
      </div>
      <Card title="Vector index" actions={<button onClick={ingest} disabled={ingesting}>{ingesting ? 'Ingesting…' : 'Re-ingest documents'}</button>}>
        {stats ? <div className="row"><span>{stats.chunks} chunks</span><span className="muted">embedding model: {stats.embedding_model}</span>{stats.chunks === 0 && <span className="badge warn">⚠ empty: ingest first</span>}</div> : <Loading />}
        <ErrorBox error={err} />
      </Card>
      <QueryBox models={order} />
      <RagRuns models={order} />
    </div>
  )
}

function QueryBox({ models }: { models: string[] }) {
  const [q, setQ] = useState('How many node failures per shard can a cluster with replication factor 3 tolerate?')
  const [model, setModel] = useState('')
  const [k, setK] = useState(3)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<unknown>(null)
  const [res, setRes] = useState<{ answer: string | null; error: string | null; chunks: Chunk[]; evaluations: EvalRow[]; trace_url: string | null; trace_id: string; retrieval_latency_s: number; generation_latency_s: number } | null>(null)
  useEffect(() => { if (!model && models.length) setModel(models[0]) }, [models, model])

  async function run() {
    setBusy(true); setErr(null)
    try { setRes(await api.ragQuery({ question: q, model, top_k: k })) } catch (e) { setErr(e) } finally { setBusy(false) }
  }
  return (
    <Card title="Ask the docs">
      <div className="stack" style={{ gap: 10 }}>
        <textarea rows={2} value={q} onChange={(e) => setQ(e.target.value)} />
        <div className="row">
          <select value={model} onChange={(e) => setModel(e.target.value)}>{models.map((m) => <option key={m}>{m}</option>)}</select>
          <span className="muted">Top-K</span>
          <input type="number" min={1} max={20} value={k} onChange={(e) => setK(Number(e.target.value))} style={{ width: 70 }} />
          <div className="spacer" />
          <button className="primary" onClick={run} disabled={busy}>{busy ? 'Running…' : 'Retrieve & answer'}</button>
        </div>
        <ErrorBox error={err} />
        {res && (
          <div className="stack" style={{ gap: 10 }}>
            <div className="row small muted">
              <span>retrieval {fmt.s(res.retrieval_latency_s, 3)}</span><span>generation {fmt.s(res.generation_latency_s)}</span>
              <TraceLink url={res.trace_url} traceId={res.trace_id} />
            </div>
            <div className="response">{res.answer ?? res.error}</div>
            <h3>Retrieved chunks (rank, source, cosine distance)</h3>
            <table>
              <thead><tr><th>#</th><th>Source</th><th className="num">Distance</th><th>Text</th></tr></thead>
              <tbody>
                {res.chunks.map((c) => (
                  <tr key={c.id}><td>{c.rank}</td><td><code>{c.id}</code><div className="muted small">{c.heading}</div></td><td className="num">{c.distance.toFixed(3)}</td><td><details><summary className="small">{c.text.slice(0, 90)}…</summary><pre>{c.text}</pre></details></td></tr>
                ))}
              </tbody>
            </table>
            <h3>Evaluations</h3>
            <EvalTable rows={res.evaluations} />
          </div>
        )}
      </div>
    </Card>
  )
}

function RagRuns({ models }: { models: string[] }) {
  const { data: runs } = usePoll(() => api.runs('rag'), 4000)
  const [ks, setKs] = useState('1,3,5')
  const [chosen, setChosen] = useState<string[]>([])
  const [limit, setLimit] = useState('')
  const [err, setErr] = useState<unknown>(null)
  useEffect(() => { if (!chosen.length && models.length) setChosen([models[0]]) }, [models, chosen.length])
  const latest = runs?.[0]
  const summary = latest?.summary?.models ?? {}
  const variants = Object.keys(summary)
  const chart = variants.map((v) => ({
    variant: v,
    precision: summary[v].evaluators.context_precision?.avg_score ?? 0,
    recall: summary[v].evaluators.context_recall?.avg_score ?? 0,
  }))

  async function start() {
    setErr(null)
    try {
      await api.ragEval({ models: chosen, top_k_values: ks.split(',').map((x) => Number(x.trim())).filter(Boolean), limit: limit ? Number(limit) : undefined })
    } catch (e) { setErr(e) }
  }
  return (
    <Card title="Top-K comparison run (rag-nimbus-v1, 18 labelled questions)">
      <div className="row">
        {models.map((m) => (
          <label key={m} className="check"><input type="checkbox" checked={chosen.includes(m)} onChange={(e) => setChosen(e.target.checked ? [...chosen, m] : chosen.filter((x) => x !== m))} /> {m}</label>
        ))}
        <span className="muted">Top-K values</span>
        <input value={ks} onChange={(e) => setKs(e.target.value)} style={{ width: 90 }} />
        <input placeholder="Limit" value={limit} onChange={(e) => setLimit(e.target.value.replace(/\D/g, ''))} style={{ width: 70 }} />
        <button className="primary" onClick={start} disabled={!chosen.length}>Start RAG evaluation</button>
      </div>
      <ErrorBox error={err} />
      {latest && (
        <div className="stack" style={{ marginTop: 14 }}>
          <div className="row small muted"><span>Latest run: {latest.name}</span><span>{fmt.time(latest.created_at)}</span></div>
          {latest.status === 'running' && <Progress {...latest.progress} />}
          {latest.error && <ErrorBox error={latest.error} />}
          {variants.length > 0 && (
            <>
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={chart} barGap={2} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                  <CartesianGrid stroke="#2e3034" vertical={false} />
                  <XAxis dataKey="variant" stroke="#9c9c9c" fontSize={11} />
                  <YAxis domain={[0, 1]} stroke="#9c9c9c" fontSize={11} />
                  <Tooltip content={<ChartTooltip />} cursor={{ fill: '#ffffff10' }} />
                  <Legend />
                  <Bar isAnimationActive={false} dataKey="precision" name="Context precision" fill="#338ced" radius={[4, 4, 0, 0]} maxBarSize={36} />
                  <Bar isAnimationActive={false} dataKey="recall" name="Context recall" fill="#e76624" radius={[4, 4, 0, 0]} maxBarSize={36} />
                </BarChart>
              </ResponsiveContainer>
              <p className="muted small">Typical pattern: larger K raises recall (the needed doc is more likely included) and lowers precision (more irrelevant chunks), at the cost of longer prompts.</p>
              <table>
                <thead><tr><th>Model | K</th><th className="num">Precision</th><th className="num">Recall</th><th className="num">Faithfulness</th><th className="num">Halluc. rate</th><th className="num">Correctness</th><th className="num">Retrieval P95</th><th className="num">Generation avg</th><th className="num">Avg tokens</th></tr></thead>
                <tbody>
                  {variants.map((v) => {
                    const s = summary[v]
                    return (
                      <tr key={v}>
                        <td>{v}</td>
                        <td className="num">{fmt.score(s.evaluators.context_precision?.avg_score)}</td>
                        <td className="num">{fmt.score(s.evaluators.context_recall?.avg_score)}</td>
                        <td className="num">{fmt.score(s.evaluators.faithfulness?.avg_score)}</td>
                        <td className="num">{fmt.pct(s.hallucination_rate)}</td>
                        <td className="num">{fmt.score(s.evaluators.correctness?.avg_score)}</td>
                        <td className="num">{fmt.s(s.p95_retrieval_latency_s, 3)}</td>
                        <td className="num">{fmt.s(s.avg_generation_latency_s)}</td>
                        <td className="num">{fmt.num(s.avg_tokens_per_request)}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </>
          )}
        </div>
      )}
    </Card>
  )
}
