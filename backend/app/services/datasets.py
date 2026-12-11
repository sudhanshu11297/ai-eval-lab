"""Loading the evaluation datasets in /datasets and syncing them to Langfuse (Phase 6)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..config import PROJECT_ROOT
from ..logging_config import get_logger

log = get_logger(__name__)
DATASET_DIR = PROJECT_ROOT / "datasets"

DATASET_FILES = {
    "qa-core-v1": "qa_eval_dataset.json",
    "rag-nimbus-v1": "rag_eval_dataset.json",
    "multiturn-v1": "multiturn_eval_dataset.json",
}


@lru_cache
def load_dataset(name: str) -> dict[str, Any]:
    if name not in DATASET_FILES:
        raise KeyError(f"Unknown dataset {name!r}; known: {sorted(DATASET_FILES)}")
    return json.loads((DATASET_DIR / DATASET_FILES[name]).read_text())


def list_datasets() -> list[dict[str, Any]]:
    out = []
    for name in DATASET_FILES:
        d = load_dataset(name)
        items = d.get("cases") or d.get("conversations") or []
        cats: dict[str, int] = {}
        for it in items:
            cats[it.get("category", "?")] = cats.get(it.get("category", "?"), 0) + 1
        out.append({"name": name, "description": d.get("description"), "size": len(items), "categories": cats})
    return out


def sync_dataset_to_langfuse(client: Any, name: str) -> Any | None:
    """Create/update the dataset in Langfuse. Item ids are stable
    (<dataset>:<case id>), so re-running this upserts instead of duplicating,
    and runs of different models line up item by item in the Langfuse UI."""
    if client is None:
        return None
    data = load_dataset(name)
    try:
        client.create_dataset(name=name, description=data.get("description"), metadata={"version": data.get("version")})
    except Exception as exc:  # already exists -> fine
        log.info("langfuse_dataset_exists_or_failed", dataset=name, detail=repr(exc)[:120])
    for case in data.get("cases", []):
        client.create_dataset_item(
            dataset_name=name,
            id=f"{name}:{case['id']}",
            input={"question": case["question"], "context": case.get("reference_context", [])},
            expected_output=case.get("expected_answer"),
            metadata={k: v for k, v in case.items() if k not in ("question", "expected_answer", "reference_context")},
        )
    return client.get_dataset(name)
