import { NavLink, Route, Routes } from 'react-router-dom'
import Comparison from './pages/Comparison'
import Evaluation from './pages/Evaluation'
import MultiTurn from './pages/MultiTurn'
import Observability from './pages/Observability'
import Overview from './pages/Overview'
import Playground from './pages/Playground'
import Rag from './pages/Rag'

const PAGES = [
  { path: '/', label: 'Overview' },
  { path: '/playground', label: 'Playground' },
  { path: '/evaluation', label: 'Evaluation' },
  { path: '/comparison', label: 'Model Comparison' },
  { path: '/rag', label: 'RAG Evaluation' },
  { path: '/multiturn', label: 'Multi-Turn Evaluation' },
  { path: '/observability', label: 'Observability' },
]

export default function App() {
  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">AI Eval Lab</div>
        <div className="brand-sub">Evaluation & observability</div>
        <nav className="nav">
          {PAGES.map((p) => (
            <NavLink key={p.path} to={p.path} end={p.path === '/'}>{p.label}</NavLink>
          ))}
        </nav>
      </aside>
      <main className="main">
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/playground" element={<Playground />} />
          <Route path="/evaluation" element={<Evaluation />} />
          <Route path="/comparison" element={<Comparison />} />
          <Route path="/rag" element={<Rag />} />
          <Route path="/multiturn" element={<MultiTurn />} />
          <Route path="/observability" element={<Observability />} />
        </Routes>
      </main>
    </div>
  )
}
