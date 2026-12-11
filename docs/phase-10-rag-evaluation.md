# Phase 10: RAG evaluation

## 1. The problem

Retrieval-Augmented Generation answers questions from *your* documents: embed the
documents, retrieve the chunks closest to the question, and ask the model to answer
from them. When a RAG answer is wrong, there are two very different causes:

- **Retrieval failed**: the right chunk was never fetched (wrong embedding model, chunk too small, K too low).
- **Generation failed**: the right chunk was there, but the model ignored it, misread it, or added facts.

If you only score the final answer, you cannot tell which one to fix. RAG
evaluation measures the two stages separately.

## 2. Why each piece exists

| Piece | Why |
|---|---|
| **Fictional docs** (`rag/docs/`, 8 pages about "NimbusDB") | The models cannot know NimbusDB from training, so a correct answer *must* come from retrieval, and any invented detail is a measurable hallucination. |
| **nomic-embed-text** via Ollama `/api/embed` | Local embeddings; uses `search_document:` / `search_query:` prefixes it was trained with. |
| **Chroma** (embedded, on disk) | A real vector database with cosine distance, no extra server. |
| **Labelled dataset** (`rag_eval_dataset.json`, 18 questions) | Each question lists `relevant_docs`; 2 are deliberately unanswerable from the docs. Labels make retrieval metrics deterministic. |
| **Top-K comparison** | The same questions at K = 1, 3, 5 show the precision/recall trade-off with real numbers. |

## 3. Metrics, by stage

| Stage | Metric | Computed as |
|---|---|---|
| Retrieval | `context_precision` | relevant retrieved documents / retrieved (labels); average precision rewards relevant ones ranked first |
| Retrieval | `context_recall` | needed documents retrieved / needed (labels) |
| Generation | `faithfulness` | supported claims / claims (judge labels claims vs retrieved context) |
| Generation | `hallucination` | unsupported or contradicted claims / claims (lower is better) |
| End to end | `correctness`, `correctness_llm` | vs expected answer |
| End to end | `expected_behavior` | abstains on the 2 unanswerable questions |
| Cost | retrieval latency, generation latency, tokens | from stored rows |

Diagnosis table:

| recall | faithfulness | correctness | Likely cause |
|---|---|---|---|
| low | any | low | retriever: chunking, embeddings, K |
| high | low | low | generator: prompt, model ignores or invents |
| high | high | low | the docs are wrong/ambiguous, or the expected answer is |
| low | high | high | lucky: the model answered from another chunk; check the labels |

## 4. Architecture

```
ingest:  rag/docs/*.md ─► chunk_markdown (700 chars, 120 overlap, split on headings)
                       ─► embed (batches of 16) ─► Chroma collection "nimbus_docs"
query:   question ─► embed ─► top-K chunks (retriever span) ─► prompt rag-system v1 ─► model
                                                           └─► evaluators
eval:    for model in models, for K in [1,3,5], for case in dataset:
             retrieve → answer → evaluate (labels at document level) → store
         summary grouped by "model | k=K"
```

## 5. Files

```
rag/docs/*.md                        the knowledge base
datasets/rag_eval_dataset.json       18 labelled questions (rag-nimbus-v1)
backend/app/rag/pipeline.py          chunk_markdown, RAGService (ingest, retrieve, answer, query, eval, summarize)
frontend/src/pages/Rag.tsx           ingest, ask, see chunks + scores, run top-K evaluation, charts
```

## 6. Function by function

- `chunk_markdown(source, text)`: splits at headings first (keeps sections together), then into ~700-character windows with 120 characters of overlap so a sentence cut at a boundary still appears whole in one chunk. Each chunk id is `file.md#n`.
- `RAGService.ingest()`: rebuilds the collection from scratch (idempotent), embeds in batches, stores text + source metadata.
- `retrieve(question, k)`: query embedding → Chroma nearest neighbours; returns chunks with distances; records `rag_retrieval_duration_seconds`; traced as a **retriever** observation.
- `answer()`: compiles `rag-system` with the numbered chunks and calls the model (`purpose="rag"`).
- `query()`: interactive path; evaluates faithfulness, hallucination, relevance and context precision (judge version, since a live question has no labels).
- `_run_eval()`: the labelled experiment; retrieval metrics are computed at **document** level (chunk `monitoring.md#2` counts as `monitoring.md`).
- `summarize()`: per "model | k" variant: averages, pass rates, P50/P95 latency, and average retrieval latency.

## 7. Commands

```bash
ollama pull nomic-embed-text      # done by scripts/pull_models.sh
curl -s -X POST localhost:8000/api/rag/ingest          # {"documents": 8, "chunks": ~31}
curl -s localhost:8000/api/rag/query -H 'content-type: application/json' \
  -d '{"question":"What port does NimbusDB listen on by default?","model":"llama3.2:3b","top_k":3}' | python3 -m json.tool

# top-K experiment: 1 model, K=1,3,5, first 6 questions (~10-20 min on a MacBook Air)
curl -s localhost:8000/api/rag/evaluations -H 'content-type: application/json' \
  -d '{"models":["llama3.2:3b"],"top_k_values":[1,3,5],"limit":6}'
```

Or use the **RAG** page: *Ingest*, ask, then *Run top-K evaluation* and watch the
charts fill in.

## 8. How to verify

- `GET /api/rag/stats` shows the chunk count.
- A query returns `chunks` with `source` and `distance`; the answer cites them.
- In the top-K run: recall should rise with K; precision usually falls (more chunks, more noise). If recall is already 1.0 at K=1 for every question, your questions are too easy.
- The unanswerable questions ("How much does NimbusDB Enterprise cost?") pass `expected_behavior` only if the model abstains.

## 9. What Langfuse shows

Trace `rag-query` (or `rag-eval`, tagged `k=3`, model name): a **retriever**
observation whose output lists chunk ids, sources and distances, then the
generation whose prompt contains those exact chunks. When hallucination > 0, open
the score's comment and compare each unsupported claim with the retrieved text.
Compare two traces of the same question at K=1 and K=5 side by side.

## 10. What Prometheus / Grafana show

RAG row: retrieval latency P50/P95 (tens of milliseconds: embedding + search) vs
RAG generation latency P95 by model (seconds). The lesson: in local RAG, retrieval
is almost never the latency problem; the bigger K is, the longer the prompt and
the slower *generation* gets.

## 11. Trade-offs and limitations

- Document-level labels are coarse: a retrieved chunk from the right file may still be the wrong section.
- Without labels (live traffic), precision/recall come from the judge, which is less reliable than labels.
- Chunk size is a real trade-off: small chunks retrieve precisely but lose context; large chunks carry context but dilute similarity and cost tokens.
- 18 questions show the direction of an effect, not a precise number.

## 12. Exercise

Change `max_chars` in `chunk_markdown` from 700 to 300, re-ingest, re-run the
top-K evaluation with the same settings. Did recall at K=1 go up or down? Did
faithfulness change? Explain why.
