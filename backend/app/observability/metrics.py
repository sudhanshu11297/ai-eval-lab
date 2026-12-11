"""
Prometheus metrics (Phase 8).

How it works: the backend keeps counters/histograms in memory and serves them as
plain text at GET /metrics. Prometheus *pulls* ("scrapes") that page every 15 s
and stores each value as a time series. Grafana then queries Prometheus with
PromQL. Nothing is pushed anywhere by the app.

Metric types used here:
  Counter   - only goes up (requests, tokens, errors). Query with rate()/increase().
  Histogram - counts observations into buckets (latency). Query percentiles with
              histogram_quantile(0.95, sum by (le, model) (rate(..._bucket[5m]))).
  Gauge     - goes up and down (active requests, queue depth, memory).

Cardinality rule: every distinct combination of label values is a separate time
series. Labels here are small fixed sets (model ~4, evaluator ~12, route ~20,
status ~5). NEVER label with user IDs, session IDs, trace IDs or prompt text:
that creates a new series per request and eventually takes Prometheus down.
Per-request detail belongs in Langfuse, not Prometheus.
"""

from __future__ import annotations

import psutil
from prometheus_client import Counter, Gauge, Histogram
from prometheus_client.core import GaugeMetricFamily, REGISTRY
from prometheus_client.registry import Collector

# LLM latency spans 0.2 s (tiny prompt, warm model) to minutes (cold 7B on CPU).
# Buckets must cover that range, with more resolution where SLOs usually sit (1-15 s).
LLM_LATENCY_BUCKETS = (0.25, 0.5, 1, 2, 3, 5, 8, 13, 20, 30, 45, 60, 90, 120, 180)
EVAL_LATENCY_BUCKETS = (0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 40, 60)
HTTP_LATENCY_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 40, 60, 120)
SCORE_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

# ----- HTTP layer -------------------------------------------------------------------
HTTP_REQUESTS = Counter(
    "http_requests_total", "HTTP requests handled", ["method", "route", "status"]
)
HTTP_LATENCY = Histogram(
    "http_request_duration_seconds", "HTTP request latency", ["method", "route"], buckets=HTTP_LATENCY_BUCKETS
)
ACTIVE_REQUESTS = Gauge("http_active_requests", "HTTP requests currently in progress")
RATE_LIMITED = Counter("http_rate_limited_total", "Requests rejected with HTTP 429", ["route"])

# ----- Model layer ------------------------------------------------------------------
LLM_REQUESTS = Counter(
    "llm_requests_total", "Model calls by outcome", ["model", "purpose", "status"]
)  # purpose: answer | judge | rag | agent ; status: success | error
LLM_FAILURES = Counter(
    "llm_failed_requests_total", "Failed model calls by reason", ["model", "reason"]
)  # reason: timeout | unavailable | empty_response | invalid_output | error
LLM_LATENCY = Histogram(
    "llm_inference_duration_seconds", "Wall-clock model call duration", ["model", "purpose"], buckets=LLM_LATENCY_BUCKETS
)
LLM_TOKENS = Counter("llm_tokens_total", "Tokens processed", ["model", "type"])  # type: input | output
LLM_COST = Counter("llm_estimated_cost_usd_total", "Estimated cost (from config/pricing.json)", ["model"])
LLM_ACTIVE = Gauge("llm_active_requests", "Model calls in flight", ["model"])
LLM_TOKENS_PER_SECOND = Histogram(
    "llm_output_tokens_per_second", "Decode speed", ["model"], buckets=(1, 2, 5, 10, 15, 20, 30, 50, 80, 120)
)

# ----- Evaluation layer -------------------------------------------------------------
EVAL_DURATION = Histogram(
    "eval_duration_seconds", "Evaluator run time", ["evaluator", "method"], buckets=EVAL_LATENCY_BUCKETS
)  # method: deterministic | llm_judge
EVAL_RESULTS = Counter(
    "eval_results_total", "Evaluator outcomes", ["evaluator", "mode", "result"]
)  # mode: online | offline ; result: pass | fail | error
EVAL_SCORE = Histogram("eval_score", "Distribution of evaluator scores (0-1)", ["evaluator"], buckets=SCORE_BUCKETS)
ONLINE_EVAL_QUEUE = Gauge("online_eval_queue_depth", "Online evaluation jobs waiting")
ONLINE_EVAL_DROPPED = Counter("online_eval_dropped_total", "Online eval jobs dropped because the queue was full")

# ----- RAG layer --------------------------------------------------------------------
RAG_RETRIEVAL_LATENCY = Histogram(
    "rag_retrieval_duration_seconds", "Embedding + vector search time", buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5)
)
RAG_GENERATION_LATENCY = Histogram(
    "rag_generation_duration_seconds", "RAG answer generation time", ["model"], buckets=LLM_LATENCY_BUCKETS
)


class HostCollector(Collector):
    """CPU and memory gauges via psutil, collected at scrape time. Works when the
    backend runs natively on macOS (where /proc-based process metrics don't exist)
    and inside a Linux container (where it shows the container/VM's view)."""

    def collect(self):  # type: ignore[override]
        cpu = GaugeMetricFamily("host_cpu_usage_percent", "System-wide CPU utilisation")
        cpu.add_metric([], psutil.cpu_percent(interval=None))
        yield cpu
        vm = psutil.virtual_memory()
        mem = GaugeMetricFamily("host_memory_bytes", "System memory", labels=["state"])
        mem.add_metric(["used"], float(vm.total - vm.available))
        mem.add_metric(["total"], float(vm.total))
        yield mem
        proc = psutil.Process()
        rss = GaugeMetricFamily("backend_process_resident_memory_bytes", "Backend process RSS")
        rss.add_metric([], float(proc.memory_info().rss))
        yield rss
        pcpu = GaugeMetricFamily("backend_process_cpu_percent", "Backend process CPU utilisation")
        pcpu.add_metric([], proc.cpu_percent(interval=None))
        yield pcpu


_registered = False


def register_host_collector() -> None:
    global _registered
    if not _registered:
        REGISTRY.register(HostCollector())
        _registered = True
