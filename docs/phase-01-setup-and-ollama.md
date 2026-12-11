# Phase 1: Project setup and Ollama installation

> **Goal of this phase:** three candidate LLMs and one evaluator LLM running locally on your Mac, a project skeleton with configuration handled properly, and a script that proves it all works and prints the raw numbers (tokens, latency, GPU placement) that every later phase is built on.
>
> **Time:** about 30 minutes of work plus download time (about 11 GB on the small tier this lab now uses).
>
> **Update:** at your request the lab now runs the **small tier** by default (`qwen2.5:3b`, `llama3.2:3b`, `mistral:7b`, judge `gemma3:4b`, embeddings `nomic-embed-text`), lives in `~/Desktop/ai-eval-lab`, and all 13 phases are built. Wherever this guide shows `qwen2.5:7b` or `~/ai-eval-lab`, read `qwen2.5:3b` and `~/Desktop/ai-eval-lab`.
>
> **Versions checked on 11 December 2026:** Ollama **v0.40.21** (latest stable; v0.40.22 is still a release candidate), Python packages `httpx 0.29.0` and `python-dotenv 1.2.4`. Model tags and sizes were checked on ollama.com/library.

---

## 1. The problem we are solving

You cannot evaluate or monitor models you cannot run reliably. Before any dashboards, you need:

1. **Repeatable access to several models** through one consistent interface, so a comparison measures the models and not differences in plumbing.
2. **Raw telemetry from every call**: how many tokens went in and out, and where the time went. Evaluation and observability are mostly about collecting, storing, and comparing these numbers.
3. **Configuration that lives in one place** (`.env`), so "which model did we actually test?" always has one answer.
4. **An evaluator model that can return machine-readable output**, because an LLM judge that sometimes returns broken JSON is useless in an automated pipeline.

## 2. Why each component is needed

| Component | Why | Trade-off you accept |
|---|---|---|
| **Ollama** | Runs open-weight models locally behind one REST API (`localhost:11434`). Same request shape for Qwen, Llama, and Mistral, which keeps model adapters simple. Returns token counts and nanosecond timings in every response. | Local models are smaller and weaker than frontier API models. Hardware limits how many you can load at once. |
| **Local models instead of a paid API** | Free to run thousands of evaluation calls; no API keys; no data leaves your machine; you can see cold starts and memory effects that APIs hide. | "Cost" in this lab will be *estimated* from a pricing table you define (Phase 2), since local inference has no bill. |
| **A separate evaluator model** | An LLM-as-a-judge should not grade its own family's answers (self-preference bias). We use **Gemma 3**, a different vendor from all three candidates. | A 4B judge is weak. Its scores are *automated judgments*, never ground truth. Phase 5 measures how often it agrees with deterministic checks and with you. |
| **`.env` + `python-dotenv`** | Credentials and settings live outside code. The same code runs on your Mac, in Docker, and in CI. | You must remember to copy `.env.example` to `.env`. |
| **`httpx` (async)** | We call Ollama's REST API directly instead of an SDK, so you see exactly what crosses the wire. Async matters from Phase 2 on, when one user question fans out to three models in parallel. | Slightly more code than an SDK. |

## 3. Architecture

### Phase 1 (what you build today)

```
  ┌──────────────────────────────┐        HTTP (JSON)        ┌───────────────────────────────────────┐
  │ scripts/check_ollama.py      │ ───────────────────────▶ │ Ollama server  (localhost:11434)       │
  │  reads .env                  │   /api/version            │  runs natively on macOS                │
  │  asks every model the same   │   /api/tags               │  uses the Apple GPU via Metal          │
  │  question, prints telemetry  │   /api/chat               │                                        │
  └──────────────────────────────┘   /api/ps                 │  models on disk (~/.ollama/models):    │
                                                             │   qwen2.5:7b   llama3.2:3b             │
  ┌──────────────────────────────┐                           │   mistral:7b   gemma3:4b (judge)       │
  │ scripts/pull_models.sh       │ ── ollama pull ─────────▶ │                                        │
  └──────────────────────────────┘                           └───────────────────────────────────────┘
```

### Where this sits in the final system (for orientation only)

```
 React UI ──▶ FastAPI backend ──▶ Ollama (candidates + judge)        ◀── you are here
                  │   │
                  │   └──▶ Langfuse  (traces, spans, scores, datasets)        Phase 4+
                  └──────▶ /metrics ◀── Prometheus ◀── Grafana (PromQL)       Phase 8-9
```

**One important design decision, made now:** on a Mac, **Ollama will always run natively, never inside Docker.** Docker Desktop on macOS runs containers in a Linux VM that has no access to the Apple GPU (Metal), so containerised Ollama would be CPU-only and several times slower. In Phase 12 every other service goes into Docker Compose, and the backend reaches Ollama at `http://host.docker.internal:11434`. On a Linux machine with an NVIDIA GPU, running Ollama in Docker with GPU passthrough is fine; Phase 12 will show both options.

## 4. Folder structure

The whole project, so you know where things will go. Only the starred files exist after Phase 1.

```
ai-eval-lab/
├── README.md                      * project overview and phase index
├── .env.example                   * every setting, documented; copy to .env
├── .env                             your local copy (git-ignored, never committed)
├── .gitignore                     * keeps secrets, venvs, and run data out of git
├── requirements.txt               * Python deps for this phase
├── docs/
│   └── phase-01-setup-and-ollama.md  * this guide
├── scripts/
│   ├── pull_models.sh             * downloads every model listed in .env
│   └── check_ollama.py            * Phase 1 verification
├── backend/                         Phase 2: FastAPI app, model adapters, evaluators
├── frontend/                        Phase 3: React + Vite + TypeScript dashboard
├── datasets/                        Phase 6: evaluation test cases
├── rag/                             Phase 10: sample docs + vector store
├── infra/                           Phase 8-12: prometheus.yml, grafana provisioning, compose
└── docker-compose.yml               Phase 12
```

## 5. Hardware, memory, and GPU vs CPU inference

### What determines speed

An LLM generates one token at a time, and for each token it reads **all of its weights** from memory. So generation speed is mostly limited by **memory bandwidth**, not raw compute. That is why the same model is 5 to 20 times slower on a CPU than on a GPU: GPU memory is much faster to read.

Every call has three phases, and Ollama reports each one separately (you will see them in the check script's output):

| Phase | Ollama field | What drives it |
|---|---|---|
| **Load** (cold start) | `load_duration` | Reading weights from disk into memory. 0 if the model is already loaded. |
| **Prompt processing** ("prefill") | `prompt_eval_duration` | Input length. Parallel, so fast per token. |
| **Generation** ("decode") | `eval_duration` | Output length × per-token speed. Usually the largest part. |

This split is the first real observability lesson: when a request is slow, the fix depends on *which* part was slow. Slow load means models are being evicted; slow prefill means huge prompts (RAG context!); slow decode means the model is too big for the hardware or partly running on the CPU.

### Your machine: Apple Silicon MacBook Air

Apple Silicon has **unified memory**: CPU and GPU share the same RAM. Ollama uses the GPU through Apple's **Metal** API automatically; there is nothing to install. By default macOS lets the GPU use roughly two thirds to three quarters of total RAM. If a model does not fit in that share, part of it runs on the CPU and speed drops sharply.

Models in Ollama's library are **quantized** (weights stored in about 4 bits instead of 16), which is why a 7-billion-parameter model is a 4.4 to 4.7 GB download instead of about 14 GB. Quantization costs a little quality; that is a trade-off you will be able to measure in Phase 6.

| Your Mac's memory | What to run | Notes |
|---|---|---|
| **8 GB** | "small" tier in `.env`: `qwen2.5:3b`, `llama3.2:3b`, `mistral:7b`, judge `gemma3:4b` | Workable but tight. Close browsers during runs. Mistral 7B may partly spill to CPU. |
| **16 GB** | default tier: `qwen2.5:7b`, `llama3.2:3b`, `mistral:7b`, judge `gemma3:4b` | Comfortable one model at a time; two at once is fine. |
| **24 GB+** | default tier, judge `gemma3:12b` | A better judge; can keep several models loaded. |

Check your memory: Apple menu → About This Mac, or run `sysctl -n hw.memsize | awk '{print $1/1073741824 " GB"}'`.

### Other machines (for reference)

| Platform | GPU path | Requirements (from Ollama's docs) |
|---|---|---|
| Linux / Windows + NVIDIA | CUDA | Compute capability 5.0+, driver 550+. `nvidia-smi` should list your GPU. |
| Linux / Windows + AMD | ROCm | ROCm v7 driver stack. |
| Linux / Windows, other GPUs | Vulkan | Enabled by default when installed; disable with `OLLAMA_VULKAN=0`. |
| No supported GPU | CPU | Works everywhere. Expect 2 to 10 tokens/s for 7B models. Prefer the 3B tags. |

To deliberately force CPU on NVIDIA (useful for the exercise below), Ollama's docs say to set `CUDA_VISIBLE_DEVICES=-1`. On a Mac you can approximate it per request with `"options": {"num_gpu": 0}` (number of layers offloaded to the GPU).

### Models we use (verified tags)

| Role | Tag | Download | Context window | Vendor | Licence |
|---|---|---|---|---|---|
| Candidate | `qwen2.5:3b` (small tier, active) / `qwen2.5:7b` | 1.9 GB / 4.7 GB | 32K | Alibaba | Qwen Research (3b) / Apache 2.0 (7b) |
| Candidate | `llama3.2:3b` (= `llama3.2:latest`) | 2.0 GB | 128K | Meta | Llama 3.2 Community |
| Candidate | `mistral:7b` (v0.3) | 4.4 GB | 32K | Mistral AI | Apache 2.0 |
| Judge | `gemma3:4b` (or `gemma3:12b`, 8.2 GB) | 3.4 GB | 128K | Google | Gemma terms |
| Embeddings (Phase 10) | `nomic-embed-text` | 0.3 GB | 8K | Nomic AI | Apache 2.0 |

We pin explicit size tags (`:7b`, not `:latest`) on purpose. `latest` can move to a different model when the publisher updates it, and an evaluation result is meaningless if you don't know exactly which model produced it. Phase 2 will also record each model's digest (a content hash) with every result.

> Note the uneven sizes: Llama 3.2 has no 7B version, so we compare a 3B model against two 7B models. That is realistic (teams compare a cheap model against stronger ones all the time), but remember it when you read the comparison: Llama is expected to be faster and somewhat less accurate.

## 6. Step-by-step commands

All commands are for macOS in Terminal (zsh). Run them in order.

### 6.1 Install Ollama

**Option A (recommended): the official app.** Download from https://ollama.com/download, open the `.dmg`, drag Ollama to Applications, and launch it. A llama icon appears in the menu bar; that is the server running. The app also installs the `ollama` command-line tool.

**Option B: Homebrew.**
```bash
brew install ollama
brew services start ollama     # runs the server in the background and on login
```

Verify:
```bash
ollama -v                       # expect: ollama version is 0.40.21 (or newer)
curl http://localhost:11434/api/version
# expect: {"version":"0.40.21"}
```

### 6.2 Create the project folder

Download `ai-eval-lab.zip` from the thread. It already contains an `ai-eval-lab/` folder, so unzip it on your Desktop:

```bash
cd ~/Desktop
unzip ~/Downloads/ai-eval-lab.zip     # creates ~/Desktop/ai-eval-lab
```

Then:

```bash
cd ~/Desktop/ai-eval-lab
ls -a                           # expect: .env.example .gitignore README.md backend frontend docs datasets infra rag scripts ...
./scripts/init_env.sh           # creates .env (git-ignored) and fills every CHANGEME with a random secret
chmod +x scripts/pull_models.sh
git init                        # optional but recommended: track every phase as commits
git add . && git status         # .env must NOT appear in the list. If it does, stop and check .gitignore.
git commit -m "Phase 1: project setup and Ollama"
```

The small tier is already active in `.env.example`. With 16 GB or more you can switch `CANDIDATE_MODELS` to the default tier (instructions are in the file).

### 6.3 Create a Python environment

You have conda/mamba on this machine, but a plain virtual environment per project is simpler and matches what Docker will do later.

```bash
cd ~/Desktop/ai-eval-lab
python3 --version               # need 3.10 or newer; 3.12+ recommended
python3 -m venv .venv
source .venv/bin/activate       # your prompt now starts with (.venv)
pip install --upgrade pip
pip install -r requirements.txt
```

If a conda environment is active, run `conda deactivate` first so the two don't mix.

### 6.4 Download the models

```bash
./scripts/pull_models.sh
```

This pulls the three candidates, the judge and the embedding model (about 11 GB on the small tier, 15 GB on the default tier). Downloads resume if interrupted; just run it again. At the end it prints `ollama list`.

### 6.5 Talk to each model by hand (worth doing once)

```bash
ollama run llama3.2:3b "Explain what a token is in one sentence."
ollama run llama3.2:3b "Explain what a token is in one sentence." --verbose
```

`--verbose` prints the same timings the script will collect: `load duration`, `prompt eval count/duration/rate`, `eval count/duration/rate`. Then look at what is loaded:

```bash
ollama ps
```

The `PROCESSOR` column should say **`100% GPU`**. If it says something like `48%/52% CPU/GPU`, the model didn't fit in GPU memory. `UNTIL` shows when Ollama will unload it (5 minutes of idle by default).

Now the same thing over the REST API, which is what our backend will use:

```bash
curl -s http://localhost:11434/api/chat -d '{
  "model": "qwen2.5:7b",
  "messages": [{"role": "user", "content": "What is 2+2? Answer with a number only."}],
  "stream": false,
  "options": {"temperature": 0, "seed": 42}
}' | python3 -m json.tool
```

Find `prompt_eval_count`, `eval_count`, `load_duration`, `eval_duration` in the output. Every duration is in **nanoseconds**.

### 6.6 Run the Phase 1 check

```bash
python scripts/check_ollama.py
```

## 7. The code, function by function

### `.env.example`
Every setting the project reads, with comments. The two most important: `CANDIDATE_MODELS` (comma-separated list) and `EVALUATOR_MODEL`. `DEFAULT_TEMPERATURE=0` and `DEFAULT_SEED=42` make answers repeatable, which you need when the point is to compare models, not sample randomness. (Repeatable is not perfectly deterministic: GPU arithmetic can still cause rare differences.)

### `scripts/pull_models.sh`
Reads the model list from `.env` and runs `ollama pull` for each. The point is a single source of truth: the backend and the evaluator in later phases read the same two variables, so the models you downloaded, tested, and evaluated are guaranteed to be the same ones.

### `scripts/check_ollama.py`

| Function | What it does | Why it matters later |
|---|---|---|
| `load_settings()` | Loads `.env` and builds a frozen `Settings` object. Exits with a clear message if models aren't configured. | Phase 2 replaces this with a Pydantic `BaseSettings` class that validates types. |
| `get_version()` | `GET /api/version`. The cheapest call that proves the server is alive. | Becomes the backend's `/health` check and the Docker health check. |
| `list_installed_models()` / `is_installed()` | `GET /api/tags`, and treats `mistral` and `mistral:latest` as the same name. | Backend startup will refuse to serve a model that isn't installed, instead of failing on the first user request. |
| `chat_once()` | `POST /api/chat` with streaming off, temperature 0, a seed, and a `num_predict` cap. Measures wall-clock time itself and converts Ollama's nanosecond timings. Returns a `ChatResult`. | This is the seed of the Phase 2 model adapter. `ChatResult`'s fields are exactly what Langfuse records on a *generation* and what Prometheus will count. |
| `ChatResult.tokens_per_second` | Output tokens ÷ generation time. | The headline speed number on the Grafana model comparison panel. |
| `get_placement()` | `GET /api/ps`, compares `size_vram` to `size` to report GPU vs CPU share and the context window actually in use. | Explains latency outliers: a sudden slowdown is often a model that spilled to CPU. |
| `unload()` | Sends `keep_alive: 0` so the model leaves memory right away. | Keeps measurements honest on a laptop: four models loaded at once would cause swapping and distort every timing. |
| `judge_smoke_test()` | Asks the judge to grade one answer using a **JSON schema** passed in Ollama's `format` field, then validates the JSON and the 0-to-1 range. | Phase 5's evaluators are built on this. It also shows the first failure mode we'll handle: *invalid evaluator output*. |
| `main()` | Runs the five steps, keeps going when a single model fails, counts failures, and exits 0 or 1. | "One failure doesn't take down the others" and "exit codes for automation" are both production habits. |

## 8. How to verify it works

A passing run looks like this (your numbers will differ):

```
Step 1/5  Ollama server
  OK, Ollama 0.40.21 at http://localhost:11434

Step 2/5  Installed models
  OK      qwen2.5:7b
  OK      llama3.2:3b
  OK      mistral:7b
  OK      gemma3:4b

Step 3/5 and 4/5  Same question to every candidate, plus GPU/CPU placement
  Q: In one sentence, what is the capital of France and on which river is it located?

  qwen2.5:7b
    answer        : The capital of France is Paris, which is located on the Seine River.
    tokens        : in=45  out=17  total=62
    latency       : wall=6.81s  (load=5.20s + prompt=0.31s + generate=1.12s)
    speed         : 15.2 output tokens/s
    finished      : stop
    placement     : 100% GPU / 0% CPU, 5.6 GB loaded, context=4096
  ...
Step 5/5  Evaluator structured-output check

  Judge (gemma3:4b) graded qwen2.5:7b's answer:
    score       = 1.00   (automated judgment, NOT ground truth)
    explanation = The answer correctly states Paris and the Seine ...

PHASE 1 CHECK PASSED
```

Things to check and understand:

- [ ] Exit code is 0: `echo $?` right after the run prints `0`.
- [ ] Every model's placement says `100% GPU` (or close to it).
- [ ] **Load time dominates the first call.** Run the script twice in a row: `load` stays large, because the script unloads each model on purpose. Now run `ollama run qwen2.5:7b "hi"` twice and compare `load duration` with `--verbose`; the second is near zero. This is the "cold start" effect you will see as latency spikes in Grafana.
- [ ] Input token counts differ between models for the **same** question. Each model has its own tokenizer and chat template. This is why token counts (and cost) can't be compared across models as if they were the same unit.
- [ ] The three answers are worded differently but should all be correct. Deciding "correct" automatically, when wording differs, is exactly the problem of Phase 5.

If something fails, see section 12.

## 9. What you should see in Langfuse

**Not applicable yet.** Langfuse arrives in Phase 4. For orientation, here is how today's data will map onto it:

| Today (Phase 1) | In Langfuse (Phase 4) |
|---|---|
| One run of the question against one model | a **generation** (a special observation for an LLM call) |
| `input_tokens`, `output_tokens` | the generation's **usage** |
| `wall_clock_s` | the generation's **latency** (start to end time) |
| the question asked to all three models | one **trace** with three child generations |
| the judge's `score` and `explanation` | a **score** attached to the trace, marked as coming from an automated evaluator |

## 10. What you should see in Prometheus and Grafana

**Not applicable yet.** Prometheus arrives in Phase 8 and Grafana in Phase 9. Today's numbers become these metrics:

| Today | Prometheus metric (Phase 8) | Grafana panel (Phase 9) |
|---|---|---|
| `wall_clock_s` per model | histogram `llm_inference_duration_seconds{model=...}` | P50/P95/P99 latency by model |
| `input_tokens`, `output_tokens` | counter `llm_tokens_total{model=..., type="input"/"output"}` | token usage over time |
| failed calls | counter `llm_requests_failed_total{model=..., reason=...}` | error rate and alert |
| `tokens_per_second` | derived in PromQL from the above | model speed comparison |

Notice the label is `model`, which has 4 possible values. We will never use the question text or a user ID as a label, because each unique label value creates a new time series and would overwhelm Prometheus (the "high cardinality" problem the brief mentions).

## 11. Key concepts from this phase

- **Token:** the unit a model reads and writes; roughly ¾ of an English word. Billing, context limits, and speed are all measured in tokens.
- **Context window:** the maximum tokens (input + output) a model can attend to at once. Ollama may load a model with a smaller context than its maximum to save memory; `ollama ps` and `/api/ps` show the actual value. In RAG (Phase 10), a too-small context silently truncates your retrieved documents, which shows up as "the model ignored the context."
- **Quantization:** storing weights in fewer bits. Smaller and faster, slightly less accurate.
- **Temperature and seed:** temperature controls randomness; 0 means always pick the most likely token. A seed fixes whatever randomness remains. For evaluation runs, use both.
- **Cold start:** the first request after a model is loaded pays the load cost. Production systems hide this with warm-up requests and `keep_alive`.
- **`done_reason`:** `stop` means the model finished; `length` means it hit `num_predict` and was cut off. A truncated answer will look "wrong" to an evaluator even if it was going to be right, so always record this.

## 12. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `event=server_unreachable` | Server isn't running. Open the Ollama app, or `brew services start ollama`, or run `ollama serve` in another terminal. |
| `Error: listen tcp 127.0.0.1:11434: bind: address already in use` | Two servers: the app and `ollama serve`. Use only one. |
| `event=models_missing` | Run `./scripts/pull_models.sh`. Check spelling in `.env`. |
| Placement shows significant CPU share | Not enough GPU memory. Quit other apps, use the small tier, or use smaller tags. |
| Whole Mac freezes or swaps heavily | Too many models loaded. The script unloads after each one; also check `ollama ps` and `ollama stop <model>`. |
| `httpx.ReadTimeout` | First load on a slow disk or under memory pressure. Raise `OLLAMA_TIMEOUT_SECONDS` in `.env`. |
| `event=judge_invalid_output` | The judge returned JSON outside the schema or out of range. Rerun; if persistent, try `gemma3:12b`. Keep a note: this is a real failure mode we'll handle with retries in Phase 5. |
| `ModuleNotFoundError: httpx` | The venv isn't active: `source .venv/bin/activate`. |

## 13. Practical exercise

Do at least the first one. Exercises 2 and 3 are worth doing if you have time.

**Exercise 1: measure latency properly (P50 and P95).** One run is an anecdote. Add a `--runs N` argument to `check_ollama.py` that sends the question N times to each model **without unloading in between**, and prints the median (P50) and 95th percentile (P95) of `wall_clock_s`, plus mean tokens/second.

Hints: collect the times in a list; `statistics.median()` gives P50; for P95, sort the list and take the value at index `ceil(0.95 * n) - 1`. Move the `unload()` call so it runs after all N runs. Then answer: **how different is run 1 from runs 2 to N, and why?** (This is precisely why Grafana will show P95 rather than the average: averages hide cold starts.)

**Exercise 2: see GPU vs CPU with your own numbers.** In `chat_once`, add `"num_gpu": 0` to `options` for one run (this tells Ollama to put zero layers on the GPU). Compare tokens/second and placement against the normal run. Write down the speed-up factor; you'll use it in Phase 13 when we simulate a degraded host.

**Exercise 3: break the judge.** Remove `"format": response_format` from the payload (send the judge request without a schema) and run it 5 times. How often does the judge still return parseable JSON? What does it return when it fails? This is why we never trust free-text output from an evaluator.

## 14. Next

All phases are built. Continue with [Phase 2: FastAPI backend and model adapters](phase-02-backend-and-model-adapters.md),
or jump to [Phase 12: Docker Compose](phase-12-docker-compose.md) to start the whole stack first and read the
other guides while it runs.
