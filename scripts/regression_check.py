#!/usr/bin/env python3
"""
Regression gate (Phase 6): compare a candidate run with the baseline and exit 1 on
regression, so it can block a CI pipeline or a deploy script.

    python scripts/regression_check.py --candidate <run_id>              # vs. the marked baseline
    python scripts/regression_check.py --baseline <id> --candidate <id> --score-drop 0.03
"""
from __future__ import annotations

import argparse
import sys

import httpx


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--api", default="http://localhost:8000")
    p.add_argument("--baseline")
    p.add_argument("--candidate", required=True)
    p.add_argument("--score-drop", type=float, default=0.05)
    p.add_argument("--latency-increase", type=float, default=0.25)
    a = p.parse_args()
    with httpx.Client(base_url=a.api, timeout=30) as c:
        baseline = a.baseline
        if not baseline:
            runs = c.get("/api/evaluations/runs", params={"kind": "offline"}).raise_for_status().json()
            marked = [r for r in runs if r["is_baseline"]]
            if not marked:
                print("No baseline marked. Use --baseline or mark one in the dashboard.")
                return 2
            baseline = marked[0]["id"]
        rep = c.get("/api/evaluations/compare", params={"baseline": baseline, "candidate": a.candidate, "score_drop": a.score_drop, "latency_increase": a.latency_increase}).raise_for_status().json()
    print(f"baseline  {rep['baseline']['name']} ({rep['baseline']['prompt_version']})")
    print(f"candidate {rep['candidate']['name']} ({rep['candidate']['prompt_version']})\n")
    for x in rep["checks"]:
        flag = "REGRESSED" if x["regressed"] else "ok"
        print(f"  {x['model']:14} {x['metric']:20} {x['baseline']:8.3f} -> {x['candidate']:8.3f}  ({x['delta']:+.3f})  {flag}")
    if rep["case_flips"]:
        print(f"\n  {len(rep['case_flips'])} checks flipped pass -> fail, e.g.:")
        for f in rep["case_flips"][:10]:
            print(f"    {f['model']} {f['case_id']} {f['evaluator']}")
    print(f"\nVERDICT: {rep['verdict']}")
    return 0 if rep["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
