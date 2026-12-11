#!/usr/bin/env python3
"""
check_ollama.py: Phase 1 verification for the AI Evaluation & Observability Lab.

What this script proves, step by step:
  1. The Ollama server is reachable and tells us its version.
  2. Every model in .env (3 candidates + 1 evaluator) is downloaded.
  3. Each candidate answers the SAME question, deterministically
     (temperature 0, fixed seed), and we record the raw telemetry that the
     rest of the project is built on: input tokens, output tokens, latency
     broken into load / prompt-processing / generation, and tokens per second.
  4. Each model's placement: did it run on the GPU or fall back to the CPU?
  5. The evaluator can return STRUCTURED JSON that matches a schema. That is
     the foundation of LLM-as-a-judge in Phase 5.

Nothing here is sent to Langfuse or Prometheus yet. Those come in Phases 4
and 8. But every number printed below is exactly what we will later send there.

Run from the project root:
    python scripts/check_ollama.py              # full check
    python scripts/check_ollama.py --skip-judge # skip step 5
Exit code 0 = everything passed, 1 = something failed (useful in CI later).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from dotenv import load_dotenv

# -----------------------------------------------------------------------------
# Logging: one line per event, key=value style. This is the simplest form of
# *structured logging*: easy for a human to read and easy for a machine to grep.
# Phase 2 upgrades this to JSON logs.
# -----------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s level=%(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("check_ollama")
# httpx logs every request at INFO; that is noise for this script, so quiet it.
logging.getLogger("httpx").setLevel(logging.WARNING)

NS_PER_SECOND = 1_000_000_000  # Ollama reports every duration in NANOseconds

# The single fixed question every candidate answers. Fixed input is what makes a
# comparison fair: if the questions differ, you are comparing questions, not models.
SMOKE_QUESTION = "In one sentence, what is the capital of France and on which river is it located?"


# -----------------------------------------------------------------------------
# Settings
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class Settings:
    """Everything configurable, read from environment variables (.env)."""

    base_url: str
    timeout_s: float
    candidates: list[str]
    evaluator: str
    temperature: float
    seed: int
    max_tokens: int


def load_settings() -> Settings:
    """Load .env from the project root and build a Settings object.

    We read configuration from the environment instead of hard-coding it, so the
    same code works on your Mac, in Docker (Phase 12) and in CI, with only the
    environment changing. This is the "12-factor app" config rule.
    """
    project_root = Path(__file__).resolve().parent.parent
    load_dotenv(project_root / ".env")  # does nothing if .env is missing

    candidates = [m.strip() for m in os.getenv("CANDIDATE_MODELS", "").split(",") if m.strip()]
    evaluator = os.getenv("EVALUATOR_MODEL", "").strip()
    if not candidates or not evaluator:
        log.error("event=config_error detail='CANDIDATE_MODELS and EVALUATOR_MODEL must be set. Did you run: cp .env.example .env ?'")
        sys.exit(1)

    return Settings(
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        timeout_s=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "300")),
        candidates=candidates,
        evaluator=evaluator,
        temperature=float(os.getenv("DEFAULT_TEMPERATURE", "0")),
        seed=int(os.getenv("DEFAULT_SEED", "42")),
        max_tokens=int(os.getenv("SMOKE_TEST_MAX_TOKENS", "128")),
    )


# -----------------------------------------------------------------------------
# Result type for one model call
# -----------------------------------------------------------------------------
@dataclass
class ChatResult:
    """The telemetry of one model call. These fields map 1:1 onto what Langfuse
    calls a *generation* (Phase 4) and onto Prometheus metrics (Phase 8)."""

    model: str
    answer: str
    input_tokens: int        # prompt_eval_count: tokens the model READ
    output_tokens: int       # eval_count: tokens the model WROTE
    wall_clock_s: float      # what the user experiences, measured by us
    load_s: float            # time spent loading weights into memory (cold start)
    prompt_eval_s: float     # time to process the input ("prefill")
    generation_s: float      # time to produce the output ("decode")
    done_reason: str         # "stop" = finished naturally, "length" = hit max_tokens

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def tokens_per_second(self) -> float:
        """Decode speed. The single best number for 'how fast does this model feel'."""
        return self.output_tokens / self.generation_s if self.generation_s > 0 else 0.0


# -----------------------------------------------------------------------------
# Ollama API helpers. Each one wraps exactly one REST endpoint.
# -----------------------------------------------------------------------------
async def get_version(client: httpx.AsyncClient) -> str:
    """GET /api/version: cheapest possible liveness check. Later this becomes the
    body of the backend's /health endpoint and of the Docker health check."""
    resp = await client.get("/api/version")
    resp.raise_for_status()
    return resp.json()["version"]


async def list_installed_models(client: httpx.AsyncClient) -> set[str]:
    """GET /api/tags: models present on disk (what `ollama list` shows)."""
    resp = await client.get("/api/tags")
    resp.raise_for_status()
    return {m["name"] for m in resp.json().get("models", [])}


def is_installed(model: str, installed: set[str]) -> bool:
    """Ollama stores 'mistral' as 'mistral:latest'. Treat a bare name as ':latest'
    so the comparison works either way."""
    name = model if ":" in model else f"{model}:latest"
    return name in installed


async def chat_once(
    client: httpx.AsyncClient,
    settings: Settings,
    model: str,
    messages: list[dict],
    response_format: dict | None = None,
) -> ChatResult:
    """POST /api/chat with streaming off, and turn the reply into a ChatResult.

    Key request fields:
      stream=False       one JSON object back instead of a token stream. Easier to
                         measure now; Phase 3 adds streaming for the UI.
      options.temperature=0 and options.seed   repeatable output for fair comparison.
      options.num_predict   cap on output tokens, so a rambling model can't stall us.
      keep_alive="2m"    keep the model in memory 2 minutes after the call, so
                         we can inspect where it is loaded (see get_placement).
      format             optional JSON schema; Ollama then constrains the output
                         to valid JSON of that shape ("structured outputs").
    """
    payload: dict = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": "2m",
        "options": {
            "temperature": settings.temperature,
            "seed": settings.seed,
            "num_predict": settings.max_tokens,
        },
    }
    if response_format is not None:
        payload["format"] = response_format

    started = time.perf_counter()  # monotonic clock: right tool for measuring durations
    resp = await client.post("/api/chat", json=payload)
    wall_clock = time.perf_counter() - started
    resp.raise_for_status()
    body = resp.json()

    # .get(..., 0): some fields can be absent (e.g. prompt_eval_count when the whole
    # prompt came from cache). Missing telemetry must never crash the request path.
    return ChatResult(
        model=model,
        answer=body.get("message", {}).get("content", "").strip(),
        input_tokens=body.get("prompt_eval_count", 0),
        output_tokens=body.get("eval_count", 0),
        wall_clock_s=wall_clock,
        load_s=body.get("load_duration", 0) / NS_PER_SECOND,
        prompt_eval_s=body.get("prompt_eval_duration", 0) / NS_PER_SECOND,
        generation_s=body.get("eval_duration", 0) / NS_PER_SECOND,
        done_reason=body.get("done_reason", "unknown"),
    )


async def get_placement(client: httpx.AsyncClient, model: str) -> str:
    """GET /api/ps: which models are loaded right now, and how much of each sits
    in GPU memory (size_vram) versus total size (size).

        size_vram == size   -> 100% GPU   (fast)
        size_vram == 0      -> 100% CPU   (slow, typically 5-20x)
        anything between    -> split; layers that didn't fit run on the CPU

    On Apple Silicon "VRAM" is the share of unified memory the GPU (Metal) uses.
    """
    resp = await client.get("/api/ps")
    resp.raise_for_status()
    target = model if ":" in model else f"{model}:latest"
    for m in resp.json().get("models", []):
        if m.get("name") == target:
            size, vram = m.get("size", 0), m.get("size_vram", 0)
            if size == 0:
                return "unknown"
            gpu_pct = round(100 * vram / size)
            ctx = m.get("context_length", "?")
            return f"{gpu_pct}% GPU / {100 - gpu_pct}% CPU, {size / 1e9:.1f} GB loaded, context={ctx}"
    return "not loaded (already unloaded?)"


async def unload(client: httpx.AsyncClient, model: str) -> None:
    """Free memory by sending keep_alive=0 with no prompt. On a 16 GB laptop,
    loading four models at once would push the machine into swap and make
    every latency number meaningless, so we test them one at a time."""
    await client.post("/api/generate", json={"model": model, "keep_alive": 0})


# -----------------------------------------------------------------------------
# The judge smoke test (preview of Phase 5)
# -----------------------------------------------------------------------------
# A JSON schema the judge MUST follow. Constraining the output format is the
# first line of defence against "invalid output" from an evaluator.
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "number", "minimum": 0, "maximum": 1},
        "explanation": {"type": "string"},
    },
    "required": ["score", "explanation"],
}


async def judge_smoke_test(client: httpx.AsyncClient, settings: Settings, candidate: ChatResult) -> bool:
    """Ask the evaluator model to grade one candidate answer and check that it
    returns valid, in-range JSON. We are NOT checking whether the grade is
    right yet; only that the plumbing works. Whether a judge can be trusted is
    a Phase 5 topic, and the honest answer is 'only after you measure it
    against human labels'."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict grader. Score the ANSWER for factual correctness "
                "against the REFERENCE from 0 (wrong) to 1 (fully correct). "
                "Respond only with JSON matching the given schema."
            ),
        },
        {
            "role": "user",
            "content": (
                f"QUESTION: {SMOKE_QUESTION}\n"
                "REFERENCE: Paris is the capital of France and it lies on the Seine.\n"
                f"ANSWER: {candidate.answer}"
            ),
        },
    ]
    result = await chat_once(client, settings, settings.evaluator, messages, response_format=JUDGE_SCHEMA)
    try:
        verdict = json.loads(result.answer)
        score = float(verdict["score"])
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"score {score} outside [0, 1]")
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        log.error("event=judge_invalid_output model=%s error=%r raw=%r", settings.evaluator, exc, result.answer[:200])
        return False

    print(f"\n  Judge ({settings.evaluator}) graded {candidate.model}'s answer:")
    print(f"    score       = {score:.2f}   (automated judgment, NOT ground truth)")
    print(f"    explanation = {verdict['explanation'][:160]}")
    print(f"    judge cost  = {result.total_tokens} tokens, {result.wall_clock_s:.2f}s")
    return True


# -----------------------------------------------------------------------------
# Pretty printing
# -----------------------------------------------------------------------------
def print_result(r: ChatResult, placement: str) -> None:
    print(f"\n  {r.model}")
    print(f"    answer        : {r.answer[:150]}")
    print(f"    tokens        : in={r.input_tokens}  out={r.output_tokens}  total={r.total_tokens}")
    print(
        f"    latency       : wall={r.wall_clock_s:.2f}s  "
        f"(load={r.load_s:.2f}s + prompt={r.prompt_eval_s:.2f}s + generate={r.generation_s:.2f}s)"
    )
    print(f"    speed         : {r.tokens_per_second:.1f} output tokens/s")
    print(f"    finished      : {r.done_reason}")
    print(f"    placement     : {placement}")


# -----------------------------------------------------------------------------
# Main flow
# -----------------------------------------------------------------------------
async def main(skip_judge: bool) -> int:
    settings = load_settings()
    failures = 0

    # One shared client = one connection pool. Separate connect and read timeouts:
    # connecting should be instant, but a cold model load can take a minute.
    timeout = httpx.Timeout(settings.timeout_s, connect=5.0)
    async with httpx.AsyncClient(base_url=settings.base_url, timeout=timeout) as client:
        # Step 1: is the server up?
        print("Step 1/5  Ollama server")
        try:
            version = await get_version(client)
        except httpx.ConnectError:
            log.error("event=server_unreachable url=%s hint='Open the Ollama app or run: ollama serve'", settings.base_url)
            return 1
        print(f"  OK, Ollama {version} at {settings.base_url}")

        # Step 2: are all models downloaded?
        print("\nStep 2/5  Installed models")
        installed = await list_installed_models(client)
        wanted = settings.candidates + [settings.evaluator]
        missing = [m for m in wanted if not is_installed(m, installed)]
        for m in wanted:
            print(f"  {'OK     ' if m not in missing else 'MISSING'} {m}")
        if missing:
            log.error("event=models_missing models=%s hint='Run: ./scripts/pull_models.sh'", ",".join(missing))
            return 1

        # Steps 3 and 4: same question to every candidate, one at a time.
        print(f"\nStep 3/5 and 4/5  Same question to every candidate, plus GPU/CPU placement")
        print(f"  Q: {SMOKE_QUESTION}")
        results: list[ChatResult] = []
        for model in settings.candidates:
            try:
                r = await chat_once(client, settings, model, [{"role": "user", "content": SMOKE_QUESTION}])
                placement = await get_placement(client, model)
                print_result(r, placement)
                if not r.answer:
                    log.warning("event=empty_response model=%s", model)  # a failure mode we'll study in Phase 13
                    failures += 1
                results.append(r)
            except httpx.HTTPError as exc:
                # One broken model must not stop the others. Record it and move on.
                log.error("event=model_call_failed model=%s error=%r", model, exc)
                failures += 1
            finally:
                await unload(client, model)

        # Step 5: can the evaluator produce schema-valid JSON?
        if skip_judge:
            print("\nStep 5/5  Judge smoke test skipped (--skip-judge)")
        elif results:
            print(f"\nStep 5/5  Evaluator structured-output check")
            try:
                if not await judge_smoke_test(client, settings, results[0]):
                    failures += 1
            except httpx.HTTPError as exc:
                log.error("event=judge_call_failed model=%s error=%r", settings.evaluator, exc)
                failures += 1
            finally:
                await unload(client, settings.evaluator)

    print("\n" + ("PHASE 1 CHECK PASSED" if failures == 0 else f"PHASE 1 CHECK FAILED ({failures} problem(s), see log lines above)"))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify the Ollama setup for the AI Evaluation Lab.")
    parser.add_argument("--skip-judge", action="store_true", help="skip the evaluator JSON check")
    args = parser.parse_args()
    sys.exit(asyncio.run(main(args.skip_judge)))
