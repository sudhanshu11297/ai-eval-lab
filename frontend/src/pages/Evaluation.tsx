import { useEffect, useMemo, useState } from 'react'
import { api, type RegressionReport, type Run, type RunItem } from '../api'
import { Card, ErrorBox, EvalTable, fmt, Loading, MethodBadge, PassBadge, Progress, TraceLink, useModelOrder, usePoll } from '../components'

const KEY_EVALS = ['correctness', 'correctness_llm', 'faithfulness', 'hallucination', 'relevance', 'response_quality', 'expected_behavior', 'prompt_injection']

/** Evaluation: run offline evaluations on a dataset, inspect scores, check regressions. */
export default function Evaluation() {
  const order = useModelOrder()
  const { data: runs, error } = usePoll(() => api.runs('offline'), 4000)
  const [selected, setSelected] = useState<string | null>(null)
  useEffect(() => { if (!selected && runs?.length) setSelected(runs[0].id) }, [runs, selected])

  return (
    <div className="stack">
      <div>
        <h1>Offline Evaluation</h1>
        <p className="page-sub">
          Send the same dataset to every model, score each answer with deterministic checks and LLM judges, and compare
          aggregates. Mark a run as baseline, then run a candidate (new prompt or model) and check it for regressions.
        </p>
      </div>
      <StartRun models={order} onStarted={setSelected} />
      <ErrorBox error={error} />
      <Card title="Runs">
        {!runs ? <Loading /> : runs.length === 0 ? <div className="muted">No runs yet.</div> : (
          <table>
            <thead><tr><th>Started</th><th>Name</th><th>Models</th><th>Prompt</th><th>Status</th><th>Baseline</th></tr></thead>
            <tbody>
              {runs.map((r) => (
                <tr key={r.id} className="clickable" onClick={() => setSelected(r.id)} style={selected === r.id ? { outline: '1px solid var(--accent)' } : undefined}>
                  <td>{fmt.time(r.created_at)}</td>
                  <td>{r.name}</td>
                  <td>{r.models.join(', ')}</td>
                  <td><code>{r.prompt_version}</code></td>
                  <td>{r.status === 'running' ? <Progress {...r.progress} /> : r.status === 'failed' ? <span className="badge bad" title={r.error ?? ''}>✗ failed</span> : <span className="badge good">✓ done</span>}</td>
                  <td>{r.is_baseline ? <span className="badge">★ baseline</span> : ''}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
      {selected && <RunDetail id={selected} />}
      {runs && runs.filter((r) => r.status === 'completed').length >= 2 && <Regression runs={runs.filter((r) => r.status === 'completed')} />}
    </div>
  )
}

function StartRun({ models, onStarted }: { models: string[]; onStarted: (id: string) => void }) {
  const [datasets, setDatasets] = useState<{ name: string; size: number; description: string }[]>([])
  const [dataset, setDataset] = useState('qa-core-v1')
  const [chosen, setChosen] = useState<string[]>([])
  const [limit, setLimit] = useState('')
  const [promptVersion, setPromptVersion] = useState('')
  const [name, setName] = useState('')
  const [err, setErr] = useState<unknown>(null)
  useEffect(() => { api.datasets().then((d) => setDatasets(d.filter((x) => x.name === 'qa-core-v1'))).catch(setErr) }, [])
  useEffect(() => { if (!chosen.length && models.length) setChosen(models) }, [models, chosen.length])

  async function start() {
    setErr(null)
    try {
      const r = await api.startRun({ dataset, models: chosen, limit: limit ? Number(limit) : undefined, prompt_version: promptVersion ? Number(promptVersion) : undefined, name: name || undefined })
      onStarted(r.run_id)
    } catch (e) { setErr(e) }
  }
  const size = datasets.find((d) => d.name === dataset)?.size ?? 0
  const n = (limit ? Math.min(Number(limit), size) : size) * chosen.length
  return (
    <Card title="Start an offline run">
      <div className="row">
        <select value={dataset} onChange={(e) => setDataset(e.target.value)}>
          {datasets.map((d) => <option key={d.name} value={d.name}>{d.name} ({d.size} cases)</option>)}
        </select>
        {models.map((m) => (
          <label key={m} className="check">
            <input type="checkbox" checked={chosen.includes(m)} onChange={(e) => setChosen(e.target.checked ? [...chosen, m] : chosen.filter((x) => x !== m))} /> {m}
          </label>
        ))}
        <select value={promptVersion} onChange={(e) => setPromptVersion(e.target.value)}>
          <option value="">Prompt: production</option><option value="1">qa-system v1</option><option value="2">qa-system v2</option>
        </select>
        <input style={{ width: 110 }} placeholder="Limit cases" value={limit} onChange={(e) => setLimit(e.target.value.replace(/\D/g, ''))} />
        <input placeholder="Run name (optional)" value={name} onChange={(e) => setName(e.target.value)} />
        <button className="primary" disabled={!chosen.length} onClick={start}>Start run</button>
      </div>
      <p className="muted small">{n} answers plus up to 6 judge calls each. On a laptop a full run of 34 cases × 3 models can take 30–90 minutes; use "Limit" for a quick try.</p>
      <ErrorBox error={err} />
    </Card>
  )
}

function RunDetail({ id }: { id: string }) {
  const { data: run } = usePoll(() => api.run(id), 5000, [id])
  const [modelFilter, setModelFilter] = useState('')
  const [failedOnly, setFailedOnly] = useState(false)
  const [open, setOpen] = useState<string | null>(null)

  const items = useMemo(() => (run?.items ?? []).filter((it) =>
    (!modelFilter || it.model === modelFilter) &&
    (!failedOnly || it.status === 'error' || it.evaluations.some((e) => e.passed === 0 || e.passed === false))), [run, modelFilter, failedOnly])

  if (!run) return <Loading />
  const summary = run.summary?.models ?? {}
  return (
    <Card title={`Run: ${run.name}`} actions={run.status === 'completed' && !run.is_baseline ? <button onClick={() => api.setBaseline(run.id)}>★ Mark as baseline</button> : null}>
      {run.status === 'running' && <Progress {...run.progress} />}
      {run.error && <ErrorBox error={run.error} />}
      {Object.keys(summary).length > 0 && (
        <div style={{ overflowX: 'auto' }}>
          <table>
            <thead>
              <tr>
                <th>Model</th>
                {KEY_EVALS.map((e) => <th key={e} className="num">{e}</th>)}
                <th className="num">Halluc. rate</th><th className="num">Avg lat.</th><th className="num">P95 lat.</th><th className="num">Tokens</th><th className="num">Errors</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(summary).map(([m, v]) => (
                <tr key={m}>
                  <td>{m}</td>
                  {KEY_EVALS.map((e) => (
                    <td key={e} className="num" title={`pass rate ${fmt.pct(v.evaluators[e]?.pass_rate)}`}>{fmt.score(v.evaluators[e]?.avg_score)}</td>
                  ))}
                  <td className="num">{fmt.pct(v.hallucination_rate)}</td>
                  <td className="num">{fmt.s(v.avg_latency_s)}</td>
                  <td className="num">{fmt.s(v.p95_latency_s)}</td>
                  <td className="num">{fmt.num(v.total_tokens)}</td>
                  <td className="num">{fmt.pct(v.error_rate)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">Average scores 0–1 (hover for pass rate). <MethodBadge method="deterministic" /> correctness, expected_behavior, prompt_injection · <MethodBadge method="llm_judge" /> correctness_llm, faithfulness, hallucination, relevance, response_quality.</p>
        </div>
      )}
      <div className="row" style={{ margin: '16px 0 8px' }}>
        <h3 style={{ margin: 0 }}>Answers ({items.length})</h3>
        <div className="spacer" />
        <select value={modelFilter} onChange={(e) => setModelFilter(e.target.value)}>
          <option value="">All models</option>{run.models.map((m) => <option key={m}>{m}</option>)}
        </select>
        <label className="check"><input type="checkbox" checked={failedOnly} onChange={(e) => setFailedOnly(e.target.checked)} /> failures only</label>
      </div>
      <table>
        <thead><tr><th>Case</th><th>Model</th><th>Question</th><th className="num">Latency</th><th>Checks</th></tr></thead>
        <tbody>
          {items.map((it) => (
            <ItemRow key={it.id} it={it} open={open === it.id} onToggle={() => setOpen(open === it.id ? null : it.id)} />
          ))}
        </tbody>
      </table>
    </Card>
  )
}

function ItemRow({ it, open, onToggle }: { it: RunItem; open: boolean; onToggle: () => void }) {
  const fails = it.evaluations.filter((e) => e.passed === 0 || e.passed === false).length
  return (
    <>
      <tr className="clickable" onClick={onToggle}>
        <td><code>{String(it.metadata?.case_id ?? '')}</code><div className="muted small">{String(it.metadata?.category ?? '')}</div></td>
        <td>{it.model}</td>
        <td>{it.question}</td>
        <td className="num">{fmt.s(it.latency_s)}</td>
        <td>{it.status === 'error' ? <span className="badge warn">⚠ {it.error?.split(':')[0]}</span> : fails ? <span className="badge bad">✗ {fails} failed</span> : <PassBadge passed={1} />}</td>
      </tr>
      {open && (
        <tr>
          <td colSpan={5} style={{ background: 'var(--surface-2)' }}>
            <div className="stack" style={{ gap: 8 }}>
              <div className="row"><b>Response</b><div className="spacer" /><TraceLink url={it.trace_url} traceId={it.trace_id} /></div>
              <div className="response" style={{ background: 'var(--surface-1)' }}>{it.response ?? it.error}</div>
              <EvalTable rows={it.evaluations} />
            </div>
          </td>
        </tr>
      )}
    </>
  )
}

function Regression({ runs }: { runs: Run[] }) {
  const baseline = runs.find((r) => r.is_baseline) ?? runs[runs.length - 1]
  const [b, setB] = useState(baseline.id)
  const [c, setC] = useState(runs[0].id)
  const [report, setReport] = useState<RegressionReport | null>(null)
  const [err, setErr] = useState<unknown>(null)
  async function check() {
    setErr(null)
    try { setReport(await api.compare(b, c)) } catch (e) { setErr(e) }
  }
  return (
    <Card title="Regression test: candidate vs baseline">
      <div className="row">
        <span className="muted">Baseline</span>
        <select value={b} onChange={(e) => setB(e.target.value)}>{runs.map((r) => <option key={r.id} value={r.id}>{r.is_baseline ? '★ ' : ''}{r.name} · {fmt.time(r.created_at)}</option>)}</select>
        <span className="muted">Candidate</span>
        <select value={c} onChange={(e) => setC(e.target.value)}>{runs.map((r) => <option key={r.id} value={r.id}>{r.name} · {fmt.time(r.created_at)}</option>)}</select>
        <button className="primary" onClick={check} disabled={b === c}>Compare</button>
      </div>
      <ErrorBox error={err} />
      {report && (
        <div className="stack" style={{ marginTop: 12 }}>
          <div className="row">
            <b>Verdict:</b>
            {report.verdict === 'PASS' ? <span className="badge good">✓ PASS, no regressions</span> : <span className="badge bad">✗ FAIL, {report.regressions.length} regression(s)</span>}
            <span className="muted small">Tolerances: score drop &gt; {report.tolerances.score_drop}, P95 latency +{fmt.pct(report.tolerances.latency_increase, 0)}, error rate +{report.tolerances.error_rate_rise}, hallucination +{report.tolerances.hallucination_rise}</span>
          </div>
          <table>
            <thead><tr><th>Model</th><th>Metric</th><th className="num">Baseline</th><th className="num">Candidate</th><th className="num">Δ</th><th>Result</th></tr></thead>
            <tbody>
              {report.checks.map((x, i) => (
                <tr key={i}>
                  <td>{x.model}</td><td>{x.metric}</td><td className="num">{x.baseline.toFixed(3)}</td><td className="num">{x.candidate.toFixed(3)}</td>
                  <td className="num">{x.delta > 0 ? '+' : ''}{x.delta.toFixed(3)}</td>
                  <td>{x.regressed ? <span className="badge bad">✗ regressed</span> : <span className="badge good">✓ ok</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {report.case_flips.length > 0 && (
            <details open>
              <summary>{report.case_flips.length} individual checks flipped from pass to fail</summary>
              <ul className="small">{report.case_flips.slice(0, 50).map((f, i) => <li key={i}>{f.model} · {f.case_id} · {f.evaluator}</li>)}</ul>
            </details>
          )}
        </div>
      )}
    </Card>
  )
}
