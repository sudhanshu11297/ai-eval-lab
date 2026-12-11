"""Offline aggregation and regression gating (Phases 6 and 13)."""

from app.services.offline import aggregate, percentile, regression_report


def test_percentile_nearest_rank():
    v = list(range(1, 101))
    assert percentile(v, 50) == 50
    assert percentile(v, 95) == 95
    assert percentile(v, 99) == 99
    assert percentile([], 50) is None


def _ix(model, status="success", lat=1.0):
    return {"model": model, "status": status, "latency_s": lat, "input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "cost_usd": None}


def _ev(model, evaluator, score, passed, case="c1"):
    return {"model": model, "evaluator": evaluator, "score": score, "passed": passed, "error": None, "method": "deterministic", "case_id": case}


def test_aggregate_counts_errors_and_rates():
    ix = [_ix("m", lat=1), _ix("m", lat=3), _ix("m", status="error", lat=None)]
    ev = [_ev("m", "correctness", 1.0, 1), _ev("m", "correctness", 0.0, 0, "c2"), _ev("m", "hallucination", 0.5, 0), _ev("m", "hallucination", 0.0, 1, "c2")]
    s = aggregate(ix, ev)["models"]["m"]
    assert s["requests"] == 3 and s["errors"] == 1
    assert s["error_rate"] == round(1 / 3, 4)
    assert s["avg_latency_s"] == 2.0
    assert s["evaluators"]["correctness"]["pass_rate"] == 0.5
    assert s["hallucination_rate"] == 0.5
    assert s["estimated_cost_usd"] is None  # unknown price stays unknown


def _run(rid, summary):
    return {"id": rid, "name": rid, "prompt_version": "qa-system@v1", "summary": summary}


def test_regression_detects_drop_and_flip():
    base_ix = [_ix("m", lat=1.0)] * 4
    base_ev = [_ev("m", "correctness", 1.0, 1, f"c{i}") for i in range(4)]
    cand_ev = [_ev("m", "correctness", 1.0, 1, f"c{i}") for i in range(3)] + [_ev("m", "correctness", 0.0, 0, "c3")]
    base = _run("base", aggregate(base_ix, base_ev))
    cand = _run("cand", aggregate(base_ix, cand_ev))
    rep = regression_report(base, cand, base_ev, cand_ev)
    assert rep["verdict"] == "FAIL"
    assert rep["case_flips"] == [{"model": "m", "case_id": "c3", "evaluator": "correctness"}]
    same = regression_report(base, base, base_ev, base_ev)
    assert same["verdict"] == "PASS" and not same["case_flips"]


def test_regression_latency_rule():
    base = _run("b", aggregate([_ix("m", lat=1.0)] * 5, []))
    slow = _run("c", aggregate([_ix("m", lat=2.0)] * 5, []))
    rep = regression_report(base, slow, [], [])
    assert any(c["metric"] == "p95_latency_s" and c["regressed"] for c in rep["checks"])
