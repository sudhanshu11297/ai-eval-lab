import { useEffect, useState } from 'react'
import { api, type ModelsResponse } from '../api'
import { Card, ErrorBox, Loading } from '../components'

const FAULTS = ['none', 'slow', 'timeout', 'unavailable', 'error', 'empty', 'invalid_output', 'hallucinate']

/** Observability: links to Langfuse / Grafana / Prometheus, concepts, and fault injection. */
export default function Observability() {
  const [links, setLinks] = useState<Record<string, string | null> | null>(null)
  const [models, setModels] = useState<ModelsResponse | null>(null)
  const [err, setErr] = useState<unknown>(null)
  useEffect(() => {
    api.links().then(setLinks).catch(setErr)
    api.models().then(setModels).catch(setErr)
  }, [])

  return (
    <div className="stack">
      <div>
        <h1>Observability</h1>
        <p className="page-sub">Langfuse answers "what happened in THIS request?". Prometheus + Grafana answer "how is the system behaving overall?". You need both.</p>
      </div>
      <ErrorBox error={err} />
      {!links ? <Loading /> : (
        <div className="grid cols-4">
          <LinkCard title="Langfuse" url={links.langfuse} text="Traces, sessions, scores, prompts, datasets" />
          <LinkCard title="Grafana dashboard" url={links.grafana_dashboard} text="Latency percentiles, errors, tokens, eval pass rates, alerts" />
          <LinkCard title="Prometheus" url={links.prometheus_targets} text="Scrape targets and raw PromQL" />
          <LinkCard title="Backend /metrics" url={`${links.backend_metrics}`} text="The raw text Prometheus scrapes" />
        </div>
      )}
      <div className="grid cols-2">
        <Card title="Langfuse vocabulary">
          <table>
            <tbody>
              <tr><td><b>Trace</b></td><td>One end-to-end interaction, e.g. one Playground question.</td></tr>
              <tr><td><b>Observation</b></td><td>Any step inside a trace. Spans, generations and events are observations.</td></tr>
              <tr><td><b>Span</b></td><td>A timed step, e.g. "model:llama3.2:3b", "retrieve", "eval:faithfulness".</td></tr>
              <tr><td><b>Generation</b></td><td>A span that is an LLM call: model, input, output, tokens, cost.</td></tr>
              <tr><td><b>Score</b></td><td>A value attached to a trace/observation: evaluator results and 👍/👎.</td></tr>
              <tr><td><b>Session</b></td><td>Traces grouped by session id, e.g. the turns of one conversation.</td></tr>
            </tbody>
          </table>
        </Card>
        <Card title="PromQL you will use">
          <pre>{`# requests per second by model (5-minute average)
sum by (model) (rate(llm_requests_total[5m]))

# P95 latency by model from histogram buckets
histogram_quantile(0.95,
  sum by (le, model) (rate(llm_inference_duration_seconds_bucket[5m])))

# error rate by model
sum by (model) (rate(llm_requests_total{status="error"}[5m]))
  / sum by (model) (rate(llm_requests_total[5m]))

# evaluator pass rate over the last hour
sum by (evaluator) (increase(eval_results_total{result="pass"}[1h]))
  / sum by (evaluator) (increase(eval_results_total{result=~"pass|fail"}[1h]))`}</pre>
        </Card>
      </div>
      {models && <Chaos models={models} />}
    </div>
  )
}

function LinkCard({ title, url, text }: { title: string; url: string | null | undefined; text: string }) {
  return (
    <div className="card">
      <h2>{title}</h2>
      <p className="muted small">{text}</p>
      {url ? <a href={url} target="_blank" rel="noreferrer">Open ↗</a> : <span className="muted small">not configured</span>}
    </div>
  )
}

function Chaos({ models }: { models: ModelsResponse }) {
  const names = ['*', ...models.candidates.map((c) => c.name), models.evaluator.name]
  const [faults, setFaults] = useState(models.chaos)
  const [model, setModel] = useState(names[1] ?? '*')
  const [mode, setMode] = useState('slow')
  const [delay, setDelay] = useState(8)
  async function apply(m: string, md: string) {
    setFaults((await api.setChaos({ model: m, mode: md, delay_s: delay })) as ModelsResponse['chaos'])
  }
  return (
    <Card title="Fault injection (Phase 13)">
      <p className="muted small">Make a model misbehave on purpose, then watch the effect in Langfuse (error-level generations, failing scores) and Grafana (latency, error rate, alerts). Faults live in memory and are cleared on restart.</p>
      <div className="row">
        <select value={model} onChange={(e) => setModel(e.target.value)}>{names.map((n) => <option key={n} value={n}>{n === '*' ? 'all models' : n}</option>)}</select>
        <select value={mode} onChange={(e) => setMode(e.target.value)}>{FAULTS.map((f) => <option key={f}>{f}</option>)}</select>
        {(mode === 'slow' || mode === 'timeout') && (<><span className="muted">delay s</span><input type="number" value={delay} onChange={(e) => setDelay(Number(e.target.value))} style={{ width: 70 }} /></>)}
        <button className="primary" onClick={() => apply(model, mode)}>Apply</button>
      </div>
      <table style={{ marginTop: 10 }}>
        <thead><tr><th>Model</th><th>Active fault</th><th /></tr></thead>
        <tbody>
          {Object.keys(faults).length === 0 && <tr><td colSpan={3} className="muted">No faults active.</td></tr>}
          {Object.entries(faults).map(([m, f]) => (
            <tr key={m}><td>{m}</td><td><span className="badge warn">⚠ {f.mode}{f.delay_s ? ` ${f.delay_s}s` : ''}</span></td><td><button onClick={() => apply(m, 'none')}>Clear</button></td></tr>
          ))}
        </tbody>
      </table>
    </Card>
  )
}
