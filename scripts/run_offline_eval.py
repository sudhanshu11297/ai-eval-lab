#!/usr/bin/env python3
"""
Run an offline evaluation from the command line (Phase 6) through the backend API,
wait for it to finish, and print the per-model summary.

    python scripts/run_offline_eval.py --limit 5
    python scripts/run_offline_eval.py --models llama3.2:3b --prompt-version 1 --name "prompt v1"
    python scripts/run_offline_eval.py --baseline     # mark the finished run as baseline
"""
from __future__ import annotations

import argparse
import sys
import time

import httpx


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--api", default="http://localhost:8000")
    p.add_argument("--dataset", default="qa-core-v1")
    p.add_argument("--models", help="comma-separated; default = all candidates")
    p.add_argument("--prompt-version", type=int)
    p.add_argument("--limit", type=int)
    p.add_argument("--name")
    p.add_argument("--baseline", action="store_true", help="mark this run as the baseline when done")
    a = p.parse_args()

    body = {"dataset": a.dataset, "limit": a.limit, "prompt_version": a.prompt_version, "name": a.name}
    if a.models:
        body["models"] = a.models.split(",")
    with httpx.Client(base_url=a.api, timeout=30) as c:
        run_id = c.post("/api/evaluations/runs", json=body).raise_for_status().json()["run_id"]
        print(f"run {run_id} started")
        while True:
            run = c.get(f"/api/evaluations/runs/{run_id}").raise_for_status().json()
            pr = run["progress"] or {}
            print(f"\r  {run['status']}: {pr.get('done', 0)}/{pr.get('total', '?')}", end="", flush=True)
            if run["status"] != "running":
                break
            time.sleep(5)
        print()
        if run["status"] != "completed":
            print("FAILED:", run.get("error"))
            return 1
        for model, s in run["summary"]["models"].items():
            ev = s["evaluators"]
            def g(k: str) -> str:
                v = (ev.get(k) or {}).get("avg_score")
                return "  -  " if v is None else f"{v:.2f}"
            print(f"{model:14} correct={g('correctness')} correct_llm={g('correctness_llm')} faithful={g('faithfulness')} "
                  f"relevance={g('relevance')} quality={g('response_quality')} halluc_rate={s['hallucination_rate']} "
                  f"p95={s['p95_latency_s']}s errors={s['error_rate']}")
        if a.baseline:
            c.post(f"/api/evaluations/runs/{run_id}/baseline").raise_for_status()
            print("marked as baseline")
    print(f"run_id={run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
