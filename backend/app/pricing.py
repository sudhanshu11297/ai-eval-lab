"""
Cost estimation (Phase 2).

cost = input_tokens / 1e6 * input_price + output_tokens / 1e6 * output_price

Returns None when a model has no price entry: "unknown" must never be shown as
"free", or cost dashboards quietly under-report.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path


@lru_cache
def _load(path: str) -> dict[str, dict[str, float]]:
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text())
    return {k: v for k, v in data.items() if not k.startswith("_")}


def estimate_cost_usd(pricing_file: Path, model: str, input_tokens: int, output_tokens: int) -> float | None:
    price = _load(str(pricing_file)).get(model)
    if not price:
        return None
    return round(input_tokens / 1e6 * price["input"] + output_tokens / 1e6 * price["output"], 8)
