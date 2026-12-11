"""
RAG pipeline + RAG evaluation (Phase 10).

  ingest:   markdown docs -> chunks -> embeddings -> Chroma (local vector DB on disk)
  query:    question -> embedding -> top-K nearest chunks -> prompt with context -> answer

RAG has two places to fail, and you must measure them separately:
  RETRIEVAL   did we fetch the right chunks?     context_precision, context_recall
  GENERATION  did the model use them faithfully?  faithfulness, hallucination, correctness
A wrong answer with recall 0 is a retriever bug; a wrong answer with recall 1
is a generator (prompt/model) bug. Without this split, you fix the wrong thing.

The docs describe NimbusDB, a database that does not exist, so a model can only
answer correctly from retrieved context. Anything else is a hallucination.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import PROJECT_ROOT, Settings
from ..evaluation.base import EvalCase
from ..evaluation.engine import EvaluationEngine
from ..logging_config import get_logger
from ..models.base import ChatMessage, GenerationParams, ModelAdapter
from ..models.gateway import ModelGateway
from ..observability import metrics as m
from ..observability.tracing import Tracer
from ..prompts import PromptManager
from ..services.common import record_evals, record_interaction
from ..services.datasets import load_dataset
from ..services.offline import aggregate, percentile
from ..storage import Store, now_iso

log = get_logger(__name__)
DOCS_DIR = PROJECT_ROOT / "rag" / "docs"
COLLECTION = "nimbus_docs"


@dataclass
class Chunk:
    id: str
    source: str
    heading: str
    text: str


def chunk_markdown(source: str, text: str, max_chars: int = 700, overlap: int = 120) -> list[Chunk]:
    """Split on headings first (keeps topics together), then pack paragraphs up to
    max_chars, carrying `overlap` characters into the next chunk so a fact that
    straddles a boundary is still retrievable. Chunk size is a key RAG knob:
    too small loses context, too large dilutes relevance and wastes tokens."""
    sections = re.split(r"(?m)^(?=#{1,3} )", text)
    chunks: list[Chunk] = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        heading = section.splitlines()[0].lstrip("# ").strip()
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", section) if p.strip()]
        buf = ""
        for p in paragraphs:
            if buf and len(buf) + len(p) + 2 > max_chars:
                chunks.append(Chunk(f"{source}#{len(chunks)}", source, heading, buf))
                buf = buf[-overlap:] + "\n\n" + p
            else:
                buf = f"{buf}\n\n{p}" if buf else p
        if buf:
            chunks.append(Chunk(f"{source}#{len(chunks)}", source, heading, buf))
    return chunks


class RAGService:
    def __init__(self, settings: Settings, adapter: ModelAdapter, gateway: ModelGateway, tracer: Tracer, prompts: PromptManager, engine: EvaluationEngine, store: Store) -> None:
        import chromadb

        self.s = settings
        self.adapter = adapter
        self.gateway = gateway
        self.tracer = tracer
        self.prompts = prompts
        self.engine = engine
        self.store = store
        self.chroma = chromadb.PersistentClient(path=str(settings.chroma_path))
        self._tasks: dict[str, asyncio.Task] = {}

    def _collection(self):
        return self.chroma.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    # nomic-embed-text was trained with task prefixes; using them improves retrieval.
    def _doc_text(self, t: str) -> str:
        return f"search_document: {t}" if "nomic" in self.s.embedding_model else t

    def _query_text(self, t: str) -> str:
        return f"search_query: {t}" if "nomic" in self.s.embedding_model else t

    async def ingest(self, docs_dir: Path = DOCS_DIR) -> dict[str, Any]:
        started = time.perf_counter()
        chunks: list[Chunk] = []
        for path in sorted(docs_dir.glob("*.md")):
            chunks.extend(chunk_markdown(path.name, path.read_text()))
        embeddings: list[list[float]] = []
        for i in range(0, len(chunks), 16):  # batch embedding calls
            batch = chunks[i : i + 16]
            embeddings.extend(await self.adapter.embed(self.s.embedding_model, [self._doc_text(c.text) for c in batch]))
        # Re-ingest from scratch so the index always matches the docs on disk.
        try:
            self.chroma.delete_collection(COLLECTION)
        except Exception:
            pass
        col = self._collection()
        col.add(
            ids=[c.id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "heading": c.heading} for c in chunks],
        )
        info = {"documents": len({c.source for c in chunks}), "chunks": len(chunks), "embedding_model": self.s.embedding_model, "seconds": round(time.perf_counter() - started, 2)}
        log.info("rag_ingested", **info)
        return info

    def stats(self) -> dict[str, Any]:
        col = self._collection()
        return {"chunks": col.count(), "embedding_model": self.s.embedding_model, "collection": COLLECTION}

    async def retrieve(self, question: str, top_k: int) -> tuple[list[dict[str, Any]], float]:
        started = time.perf_counter()
        with self.tracer.observation("retrieve", as_type="retriever", input={"question": question, "top_k": top_k}) as span:
            [qvec] = await self.adapter.embed(self.s.embedding_model, [self._query_text(question)])
            res = await asyncio.to_thread(self._collection().query, query_embeddings=[qvec], n_results=top_k)
            chunks = [
                {"id": cid, "source": meta["source"], "heading": meta["heading"], "text": doc, "distance": round(dist, 4), "rank": i + 1}
                for i, (cid, doc, meta, dist) in enumerate(zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]))
            ]
            elapsed = time.perf_counter() - started
            span.update(output=[{k: c[k] for k in ("id", "source", "distance")} for c in chunks], metadata={"latency_s": round(elapsed, 4)})
        m.RAG_RETRIEVAL_LATENCY.observe(elapsed)
        return chunks, elapsed

    async def answer(self, question: str, model: str, top_k: int) -> dict[str, Any]:
        chunks, retrieval_s = await self.retrieve(question, top_k)
        prompt = self.prompts.get("rag-system")
        context = "\n\n".join(f"[{c['source']}] {c['text']}" for c in chunks)
        messages = [ChatMessage(role="system", content=prompt.compile(context=context)), ChatMessage(role="user", content=question)]
        outcome = await self.gateway.call(model, messages, GenerationParams(temperature=0.0, seed=self.s.default_seed, max_tokens=self.s.max_output_tokens), purpose="rag", prompt=prompt.langfuse_prompt)
        m.RAG_GENERATION_LATENCY.labels(model).observe(outcome.latency_s)
        return {"chunks": chunks, "retrieval_s": retrieval_s, "outcome": outcome, "prompt": prompt}

    async def query(self, question: str, model: str, top_k: int, *, evaluate: bool = True, session_id: str | None = None) -> dict[str, Any]:
        """Interactive RAG query (RAG page): answer + retrieved chunks + evaluations."""
        with self.tracer.trace("rag-query", input={"question": question, "top_k": top_k, "model": model}, session_id=session_id, user_id="user-demo-001", tags=["rag", f"k={top_k}"]) as root:
            res = await self.answer(question, model, top_k)
            outcome = res["outcome"]
            iid = await record_interaction(
                self.store, outcome, source="rag", question=question, trace_id=root.trace_id, session_id=session_id,
                prompt_name=res["prompt"].name, prompt_version=res["prompt"].label, context=[c["text"] for c in res["chunks"]],
                metadata={"top_k": top_k, "retrieval_s": res["retrieval_s"], "retrieved": [c["id"] for c in res["chunks"]]},
            )
            evals = []
            if evaluate and outcome.ok:
                case = EvalCase(question=question, answer=outcome.result.text, context=[c["text"] for c in res["chunks"]])
                results = await self.engine.evaluate(case, ["faithfulness", "hallucination", "relevance", "context_precision"], mode="online")
                await record_evals(self.store, self.tracer, results, mode="online", interaction_id=iid, trace_id=root.trace_id, observation_id=outcome.observation_id, model=model)
                evals = [r.model_dump() for r in results]
            root.update(output=outcome.result.text if outcome.ok else outcome.error)
            trace_id = root.trace_id
        return {
            "trace_id": trace_id,
            "trace_url": await asyncio.to_thread(self.tracer.trace_url, trace_id),
            "answer": outcome.result.text if outcome.ok else None,
            "error": outcome.error,
            "chunks": res["chunks"],
            "retrieval_latency_s": round(res["retrieval_s"], 4),
            "generation_latency_s": round(outcome.latency_s, 3),
            "evaluations": evals,
        }

    # ----- RAG evaluation run ---------------------------------------------------------
    async def start_eval(self, models: list[str], top_k_values: list[int], limit: int | None = None) -> str:
        run_id = await self.store.insert(
            "eval_runs",
            {"name": f"RAG | k={','.join(map(str, top_k_values))}", "kind": "rag", "dataset": "rag-nimbus-v1", "models": models,
             "prompt_version": self.prompts.get("rag-system").label, "status": "running", "progress": {"done": 0, "total": 0},
             "config": {"top_k_values": top_k_values, "limit": limit, "embedding_model": self.s.embedding_model}},
        )
        self._tasks[run_id] = asyncio.create_task(self._run_eval(run_id, models, top_k_values, limit))
        return run_id

    async def _run_eval(self, run_id: str, models: list[str], top_k_values: list[int], limit: int | None) -> None:
        try:
            if self.stats()["chunks"] == 0:
                await self.ingest()
            cases = load_dataset("rag-nimbus-v1")["cases"][: limit or None]
            progress = {"done": 0, "total": len(cases) * len(models) * len(top_k_values)}
            for model in models:
                for k in top_k_values:
                    for case in cases:
                        with self.tracer.trace("rag-eval", input={"question": case["question"]}, session_id=f"run-{run_id[:8]}", user_id="eval-runner", tags=["rag-eval", model, f"k={k}"], metadata={"run_id": run_id, "case_id": case["id"]}) as root:
                            res = await self.answer(case["question"], model, k)
                            outcome = res["outcome"]
                            retrieved_docs = [c["source"] for c in res["chunks"]]
                            iid = await record_interaction(
                                self.store, outcome, source="rag_eval", question=case["question"], trace_id=root.trace_id, run_id=run_id,
                                prompt_name=res["prompt"].name, prompt_version=res["prompt"].label, context=[c["text"] for c in res["chunks"]],
                                metadata={"top_k": k, "retrieval_s": res["retrieval_s"], "retrieved": [c["id"] for c in res["chunks"]], "case_id": case["id"]},
                            )
                            if outcome.ok:
                                ec = EvalCase(
                                    case_id=case["id"], question=case["question"], answer=outcome.result.text,
                                    expected_answer=case["expected_answer"], key_facts=case.get("key_facts", []),
                                    context=[c["text"] for c in res["chunks"]], retrieved_ids=retrieved_docs,
                                    relevant_ids=case.get("relevant_docs", []), expected_behavior=case.get("expected_behavior"),
                                )
                                names = ["correctness", "correctness_llm", "faithfulness", "hallucination", "expected_behavior"]
                                if case.get("relevant_docs"):
                                    names += ["context_precision", "context_recall"]
                                results = await self.engine.evaluate(ec, names, mode="offline")
                                await record_evals(self.store, self.tracer, results, mode="offline", interaction_id=iid, trace_id=root.trace_id, observation_id=outcome.observation_id, model=model, run_id=run_id, case_id=case["id"])
                            root.update(output=outcome.result.text if outcome.ok else outcome.error)
                        progress["done"] += 1
                        await self.store.update("eval_runs", run_id, {"progress": progress})
            await self.store.update("eval_runs", run_id, {"status": "completed", "finished_at": now_iso(), "summary": await self.summarize(run_id)})
        except Exception as exc:
            log.error("rag_eval_failed", run_id=run_id, error=repr(exc))
            await self.store.update("eval_runs", run_id, {"status": "failed", "error": repr(exc), "finished_at": now_iso()})
        finally:
            self.tracer.flush()

    async def summarize(self, run_id: str) -> dict[str, Any]:
        """Aggregate per (model, top_k) variant so different K values can be compared."""
        inter = await self.store.query("SELECT * FROM interactions WHERE run_id = ?", (run_id,))
        evals = await self.store.query("SELECT * FROM eval_results WHERE run_id = ?", (run_id,))
        variant = {i["id"]: f"{i['model']} | k={i['metadata'].get('top_k')}" for i in inter}
        inter_v = [{**i, "model": variant[i["id"]]} for i in inter]
        evals_v = [{**e, "model": variant.get(e["interaction_id"], e["model"])} for e in evals]
        summary = aggregate(inter_v, evals_v)
        for v, stats in summary["models"].items():
            rl = [i["metadata"].get("retrieval_s") for i in inter_v if i["model"] == v and i["metadata"].get("retrieval_s") is not None]
            stats["avg_retrieval_latency_s"] = round(sum(rl) / len(rl), 4) if rl else None
            stats["p95_retrieval_latency_s"] = round(percentile(rl, 95), 4) if rl else None
            stats["avg_generation_latency_s"] = stats["avg_latency_s"]
        return summary
