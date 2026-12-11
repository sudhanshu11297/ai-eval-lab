"""
Local result store (SQLite).

Langfuse is the place to *inspect* individual traces; this store is what the
dashboard reads for aggregates (averages, P95, pass rates, run history), so the
frontend works from real data even when Langfuse is down. Nothing here is ever
synthetic: rows are written only by real model calls and real evaluator runs.

SQLite calls are blocking, so the async API wraps them in asyncio.to_thread.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS interactions (
    id TEXT PRIMARY KEY, created_at TEXT, source TEXT, run_id TEXT,
    trace_id TEXT, observation_id TEXT, session_id TEXT, user_id TEXT,
    model TEXT, model_digest TEXT, prompt_name TEXT, prompt_version TEXT,
    question TEXT, context TEXT, response TEXT,
    input_tokens INTEGER, output_tokens INTEGER, total_tokens INTEGER,
    latency_s REAL, tokens_per_second REAL, cost_usd REAL,
    status TEXT, error TEXT, finish_reason TEXT, metadata TEXT
);
CREATE INDEX IF NOT EXISTS ix_inter_model ON interactions(model, created_at);
CREATE INDEX IF NOT EXISTS ix_inter_run ON interactions(run_id);
CREATE INDEX IF NOT EXISTS ix_inter_trace ON interactions(trace_id);

CREATE TABLE IF NOT EXISTS eval_results (
    id TEXT PRIMARY KEY, created_at TEXT, interaction_id TEXT, trace_id TEXT, run_id TEXT,
    case_id TEXT, model TEXT, evaluator TEXT, method TEXT, mode TEXT,
    score REAL, passed INTEGER, threshold REAL, higher_is_better INTEGER,
    explanation TEXT, evidence TEXT, error TEXT, duration_s REAL
);
CREATE INDEX IF NOT EXISTS ix_eval_run ON eval_results(run_id);
CREATE INDEX IF NOT EXISTS ix_eval_inter ON eval_results(interaction_id);

CREATE TABLE IF NOT EXISTS eval_runs (
    id TEXT PRIMARY KEY, created_at TEXT, finished_at TEXT, name TEXT, kind TEXT,
    dataset TEXT, models TEXT, prompt_version TEXT, status TEXT, progress TEXT,
    summary TEXT, config TEXT, is_baseline INTEGER DEFAULT 0, error TEXT
);

CREATE TABLE IF NOT EXISTS feedback (
    id TEXT PRIMARY KEY, created_at TEXT, trace_id TEXT, interaction_id TEXT,
    value INTEGER, comment TEXT
);

CREATE TABLE IF NOT EXISTS conversation_turns (
    id TEXT PRIMARY KEY, created_at TEXT, session_id TEXT, model TEXT,
    turn INTEGER, role TEXT, content TEXT, trace_id TEXT
);
CREATE INDEX IF NOT EXISTS ix_turns_session ON conversation_turns(session_id, turn);
"""

JSON_COLUMNS = {"evidence", "metadata", "models", "summary", "config", "progress", "context"}


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def new_id() -> str:
    return uuid.uuid4().hex


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")  # readers don't block the writer
        self._conn.executescript(SCHEMA)
        self._lock = threading.Lock()

    # ----- low level ------------------------------------------------------------------
    def _encode(self, row: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for k, v in row.items():
            if k in JSON_COLUMNS and v is not None and not isinstance(v, str):
                v = json.dumps(v, default=str)
            elif isinstance(v, bool):
                v = int(v)
            out[k] = v
        return out

    @staticmethod
    def _decode(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        for k in JSON_COLUMNS & d.keys():
            if isinstance(d[k], str) and d[k][:1] in "[{":
                try:
                    d[k] = json.loads(d[k])
                except json.JSONDecodeError:
                    pass
        return d

    def insert_sync(self, table: str, row: dict[str, Any]) -> str:
        row = {"id": new_id(), "created_at": now_iso(), **row}
        enc = self._encode(row)
        cols = ", ".join(enc)
        marks = ", ".join("?" for _ in enc)
        with self._lock:
            self._conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", list(enc.values()))
            self._conn.commit()
        return row["id"]

    def update_sync(self, table: str, row_id: str, fields: dict[str, Any]) -> None:
        enc = self._encode(fields)
        sets = ", ".join(f"{k} = ?" for k in enc)
        with self._lock:
            self._conn.execute(f"UPDATE {table} SET {sets} WHERE id = ?", [*enc.values(), row_id])
            self._conn.commit()

    def query_sync(self, sql: str, params: tuple | list = ()) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._decode(r) for r in rows]

    def execute_sync(self, sql: str, params: tuple | list = ()) -> None:
        with self._lock:
            self._conn.execute(sql, params)
            self._conn.commit()

    # ----- async API ------------------------------------------------------------------
    async def execute(self, sql: str, params: tuple | list = ()) -> None:
        await asyncio.to_thread(self.execute_sync, sql, params)

    async def insert(self, table: str, row: dict[str, Any]) -> str:
        return await asyncio.to_thread(self.insert_sync, table, row)

    async def update(self, table: str, row_id: str, fields: dict[str, Any]) -> None:
        await asyncio.to_thread(self.update_sync, table, row_id, fields)

    async def query(self, sql: str, params: tuple | list = ()) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self.query_sync, sql, params)

    def close(self) -> None:
        self._conn.close()
