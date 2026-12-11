import { useMemo, useState } from 'react'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { Card, ChartTooltip, ErrorBox, fmt, Loading, modelColor, Stat, useModelOrder, usePoll } from '../components'

/** Overview: health and live-traffic performance (playground, RAG and agent requests). */
export default function Overview() {
  const [windowMin, setWindowMin] = useState(60)
  const { data, error } = usePoll(() => api.overview(windowMin), 10000, [windowMin])
  const order = useModelOrder()

  // Pivot rows (minute, model) -> one row per minute with a column per model.
  const { series, models } = useMemo(() => {
    const byMinute = new Map<string, Record<string, number | string>>()
    const ms = new Set<string>()
    for (const r of data?.timeseries ?? []) {
      ms.add(r.model)
      const row = byMinute.get(r.minute) ?? { minute: r.minute.slice(11) }
      row[`${r.model}__req`] = r.requests
      row[`${r.model}__lat`] = Number(r.avg_latency_s?.toFixed(3) ?? 0)
      byMinute.set(r.minute, row)
    }
    return { series: [...byMinute.values()], models: [...ms] }
  }, [data])

  if (error && !data) return <ErrorBox error={error} />
  if (!data) return <Loading />
  const errRate = data.total_requests ? data.total_errors / data.total_requests : null

  return (
    <div className="stack">
      <div className="row">
        <div>
          <h1>Overview</h1>
          <p className="page-sub">Live traffic from the Playground, RAG and agent pages, read from the backend's result store. Refreshes every 10 seconds.</p>
        </div>
        <div className="spacer" />
        <div className="seg">
          {[15, 60, 360, 1440].map((m) => (
            <button key={m} className={windowMin === m ? 'on' : ''} onClick={() => setWindowMin(m)}>
              {m < 60 ? `${m}m` : `${m / 60}h`}
            </button>
          ))}
        </div>
      </div>

      <div className="grid cols-6">
        <Stat label="Ollama" value={data.ollama.status === 'ok' ? '✓ up' : '✗ down'} note={data.ollama.version ?? data.ollama.error} />
        <Stat label="Langfuse tracing" value={data.langfuse === 'enabled' ? '✓ on' : '– off'} />
        <Stat label="Requests" value={fmt.num(data.total_requests)} note={`last ${windowMin} min`} />
        <Stat label="Error rate" value={fmt.pct(errRate)} note={`${data.total_errors} failed`} />
        <Stat label="Online eval queue" value={data.online_eval.queue_depth} note={`${data.online_eval.processed} judged since start`} />
        <Stat label="Human feedback" value={fmt.pct(data.human_feedback.positive_rate, 0)} note={`${data.human_feedback.count} ratings 👍 share`} />
      </div>

      {models.length === 0 ? (
        <div className="info-box">No traffic in this window yet. Ask something on the Playground page.</div>
      ) : (
        <div className="grid cols-2">
          <Card title="Requests per minute by model">
            <ResponsiveContainer width="100%" height={240}>
              <LineChart data={series} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
                <CartesianGrid stroke="#2e3034" vertical={false} />
                <XAxis dataKey="minute" stroke="#9c9c9c" fontSize={11} />
                <YAxis stroke="#9c9c9c" fontSize={11} allowDecimals={false} />
                <Tooltip content={<ChartTooltip />} />
                <Legend />
                {models.map((m) => (
                  <Line isAnimationActive={false} key={m} dataKey={`${m}__req`} name={m} stroke={modelColor(m, order)} strokeWidth={2} dot={{ r: 4 }} connectNulls />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </Card>
          <Card title="Average latency per minute (s)">
            <ResponsiveContainer width="100%" height={240}>
              <LineChart data={series} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
                <CartesianGrid stroke="#2e3034" vertical={false} />
                <XAxis dataKey="minute" stroke="#9c9c9c" fontSize={11} />
                <YAxis stroke="#9c9c9c" fontSize={11} />
                <Tooltip content={<ChartTooltip unit=" s" />} />
                <Legend />
                {models.map((m) => (
                  <Line isAnimationActive={false} key={m} dataKey={`${m}__lat`} name={m} stroke={modelColor(m, order)} strokeWidth={2} dot={{ r: 4 }} connectNulls />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </Card>
        </div>
      )}

      <Card title="Per-model performance (live traffic)">
        <table>
          <thead>
            <tr>
              <th>Model</th><th className="num">Requests</th><th className="num">Error rate</th><th className="num">Avg latency</th>
              <th className="num">P95 latency</th><th className="num">Tokens</th><th className="num">Online relevance</th><th className="num">Online quality</th><th className="num">Est. cost</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(data.models).map(([m, v]) => (
              <tr key={m}>
                <td><span className="swatch" style={{ background: modelColor(m, order) }} />{m}</td>
                <td className="num">{v.requests}</td>
                <td className="num">{fmt.pct(v.error_rate)}</td>
                <td className="num">{fmt.s(v.avg_latency_s)}</td>
                <td className="num">{fmt.s(v.p95_latency_s)}</td>
                <td className="num">{fmt.num(v.total_tokens)}</td>
                <td className="num">{fmt.score(v.evaluators.relevance?.avg_score)}</td>
                <td className="num">{fmt.score(v.evaluators.response_quality?.avg_score)}</td>
                <td className="num">{fmt.usd(v.estimated_cost_usd)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted small">Relevance and quality are averages of asynchronous LLM-judge scores (automated judgments, not ground truth). Cost uses the hypothetical prices in config/pricing.json.</p>
      </Card>

      <Card title="Recent errors">
        {data.recent_errors.length === 0 ? <div className="muted">No errors in this window.</div> : (
          <table>
            <thead><tr><th>Time</th><th>Model</th><th>Source</th><th>Error</th><th>Trace</th></tr></thead>
            <tbody>
              {data.recent_errors.map((e, i) => (
                <tr key={i}><td>{fmt.time(e.created_at)}</td><td>{e.model}</td><td>{e.source}</td><td>{e.error}</td><td className="small muted">{e.trace_id?.slice(0, 12)}</td></tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
    </div>
  )
}
