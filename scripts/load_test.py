#!/usr/bin/env python3
"""
Concurrent load test (Phase 13): N virtual users send questions for D seconds.

    python scripts/load_test.py --users 5 --duration 120
    python scripts/load_test.py --users 20 --duration 60 --mode single --model llama3.2:3b

While it runs, watch Grafana: request throughput, active requests, P95/P99 latency
climbing as requests queue behind MAX_CONCURRENT_MODEL_CALLS, 429s once the rate
limit is hit, and the online-eval queue growing (and dropping jobs when full).
Prints client-side percentiles at the end, to compare with Grafana's server-side view.
"""
from __future__ import annotations

import argparse
import asyncio
import math
import random
import time
from collections import Counter

import httpx

QUESTIONS = [
    "What port does Prometheus use by default?",
    "Explain P95 latency in one sentence.",
    "What is retrieval-augmented generation?",
    "What does HTTP 429 mean?",
    "Name one advantage of histograms over summaries in Prometheus.",
    "What is a trace in distributed tracing?",
]


def pct(values: list[float], p: float) -> float:
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)] if s else float("nan")


async def user(client: httpx.AsyncClient, uid: int, deadline: float, args, latencies: list[float], codes: Counter) -> None:
    while time.monotonic() < deadline:
        body = {"question": random.choice(QUESTIONS), "mode": args.mode, "user_id": f"loadtest-user-{uid:03d}", "online_eval": not args.no_eval}
        if args.mode == "single":
            body["models"] = [args.model]
        t0 = time.perf_counter()
        try:
            r = await client.post("/api/ask", json=body)
            codes[r.status_code] += 1
            if r.status_code == 200:
                latencies.append(time.perf_counter() - t0)
            elif r.status_code == 429:
                await asyncio.sleep(float(r.headers.get("retry-after", 1)))
        except httpx.HTTPError as exc:
            codes[type(exc).__name__] += 1
        await asyncio.sleep(args.think_time)


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--api", default="http://localhost:8000")
    p.add_argument("--users", type=int, default=5)
    p.add_argument("--duration", type=int, default=60)
    p.add_argument("--mode", choices=["single", "all"], default="single")
    p.add_argument("--model", default="llama3.2:3b")
    p.add_argument("--think-time", type=float, default=0.5)
    p.add_argument("--no-eval", action="store_true", help="disable async judge to isolate generation load")
    args = p.parse_args()
    latencies: list[float] = []
    codes: Counter = Counter()
    deadline = time.monotonic() + args.duration
    async with httpx.AsyncClient(base_url=args.api, timeout=600) as client:
        print(f"{args.users} users for {args.duration}s against {args.api} ...")
        await asyncio.gather(*(user(client, i, deadline, args, latencies, codes) for i in range(args.users)))
    print(f"responses: {dict(codes)}")
    if latencies:
        print(f"throughput: {len(latencies) / args.duration:.2f} successful req/s")
        print(f"latency  p50={pct(latencies, 50):.2f}s  p95={pct(latencies, 95):.2f}s  p99={pct(latencies, 99):.2f}s  max={max(latencies):.2f}s")


if __name__ == "__main__":
    asyncio.run(main())
