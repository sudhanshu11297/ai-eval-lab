import { useEffect, useMemo, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, type ModelAgg, type Run } from '../api'
import { Card, ChartTooltip, fmt, Loading, modelColor, useModelOrder } from '../components'

const QUALITY = ['correctness', 'correctness_llm', 'faithfulness', 'relevance', 'response_quality']

/** Model comparison: quality, latency, tokens and errors from one completed offline run. */
export default function Comparison() {
  const order = useModelOrder()
  const [runs, setRuns] = useState<Run[] | null>(null)
  const [runId, setRunId] = useState('')
  useEffect(() => {
    api.runs('offline').then((r) => {
      const done = r.filter((x) => x.status === 'completed')
      setRuns(done)
      if (done.length) setRunId(done[0].id)
    })
  }, [])
  const run = runs?.find((r) => r.id === runId)
  const models = (run?.summary?.models ?? {}) as Record<string, ModelAgg>
  const names = Object.keys(models)

  const quality = useMemo(() => QUALITY.map((ev) => {
    const row: Record<string, string | number | null> = { evaluator: ev }
    for (const m of names) row[m] = models[m].evaluators[ev]?.avg_score ?? null
    return row
  }), [models, names])
  const perModel = (key: keyof ModelAgg) => names.map((m) => ({ model: m, value: (models[m][key] as number | null) ?? 0 }))

  if (!runs) return <Loading />
  return (
    <div className="stack">
      <div className="row">
        <div>
          <h1>Model Comparison</h1>
          <p className="page-sub">Quality, latency, tokens and errors for the same dataset, same prompt and temperature 0. One chart per measure; no mixed scales.</p>
        </div>
        <div className="spacer" />
        {runs.length > 0 && (
          <select value={runId} onChange={(e) => setRunId(e.target.value)}>
            {runs.map((r) => <option key={r.id} value={r.id}>{r.name} · {fmt.time(r.created_at)}</option>)}
          </select>
        )}
      </div>
      {!run ? <div className="info-box">No completed offline run yet. Start one on the Evaluation page.</div> : (
        <>
          <Card title="Average evaluator score (0–1, higher is better)">
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={quality} barGap={2} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                <CartesianGrid stroke="#2e3034" vertical={false} />
                <XAxis dataKey="evaluator" stroke="#9c9c9c" fontSize={11} />
                <YAxis domain={[0, 1]} stroke="#9c9c9c" fontSize={11} />
                <Tooltip content={<ChartTooltip />} cursor={{ fill: '#ffffff10' }} />
                <Legend />
                {names.map((m) => <Bar isAnimationActive={false} key={m} dataKey={m} fill={modelColor(m, order)} radius={[4, 4, 0, 0]} maxBarSize={36} />)}
              </BarChart>
            </ResponsiveContainer>
            <p className="muted small">correctness is deterministic (key facts); the others are LLM-judge scores, i.e. automated judgments with their own error rate.</p>
          </Card>
          <div className="grid cols-2">
            <SingleBar title="P95 latency (s)" data={perModel('p95_latency_s')} order={order} unit=" s" />
            <SingleBar title="Average latency (s)" data={perModel('avg_latency_s')} order={order} unit=" s" />
            <SingleBar title="Hallucination rate (share of answers with ≥1 unsupported claim)" data={perModel('hallucination_rate')} order={order} pct />
            <SingleBar title="Error rate" data={perModel('error_rate')} order={order} pct />
            <SingleBar title="Total tokens" data={perModel('total_tokens')} order={order} />
            <SingleBar title="Average tokens per request" data={perModel('avg_tokens_per_request')} order={order} />
          </div>
          <Card title="Table view">
            <table>
              <thead><tr><th>Model</th>{QUALITY.map((q) => <th key={q} className="num">{q}</th>)}<th className="num">Halluc.</th><th className="num">P50</th><th className="num">P95</th><th className="num">P99</th><th className="num">Tokens</th><th className="num">Errors</th><th className="num">Est. cost</th></tr></thead>
              <tbody>
                {names.map((m) => (
                  <tr key={m}>
                    <td><span className="swatch" style={{ background: modelColor(m, order) }} />{m}</td>
                    {QUALITY.map((q) => <td key={q} className="num">{fmt.score(models[m].evaluators[q]?.avg_score)}</td>)}
                    <td className="num">{fmt.pct(models[m].hallucination_rate)}</td>
                    <td className="num">{fmt.s(models[m].p50_latency_s)}</td>
                    <td className="num">{fmt.s(models[m].p95_latency_s)}</td>
                    <td className="num">{fmt.s(models[m].p99_latency_s)}</td>
                    <td className="num">{fmt.num(models[m].total_tokens)}</td>
                    <td className="num">{fmt.pct(models[m].error_rate)}</td>
                    <td className="num">{fmt.usd(models[m].estimated_cost_usd)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
        </>
      )}
    </div>
  )
}

function SingleBar({ title, data, order, unit = '', pct = false }: { title: string; data: { model: string; value: number }[]; order: string[]; unit?: string; pct?: boolean }) {
  const rows = data.map((d) => ({ ...d, value: pct ? Number((d.value * 100).toFixed(2)) : d.value }))
  return (
    <Card title={title}>
      <ResponsiveContainer width="100%" height={200}>
        <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 24, left: 8, bottom: 0 }}>
          <CartesianGrid stroke="#2e3034" horizontal={false} />
          <XAxis type="number" stroke="#9c9c9c" fontSize={11} />
          <YAxis type="category" dataKey="model" stroke="#9c9c9c" fontSize={11} width={110} />
          <Tooltip content={<ChartTooltip unit={pct ? '%' : unit} />} cursor={{ fill: '#ffffff10' }} />
          <Bar isAnimationActive={false} dataKey="value" name={title.split(' (')[0]} radius={[0, 4, 4, 0]} maxBarSize={28}
            shape={(props: unknown) => {
              const p = props as { x: number; y: number; width: number; height: number; payload: { model: string } }
              return <rect x={p.x} y={p.y} width={Math.max(p.width, 0)} height={p.height} rx={4} fill={modelColor(p.payload.model, order)} />
            }} />
        </BarChart>
      </ResponsiveContainer>
    </Card>
  )
}
