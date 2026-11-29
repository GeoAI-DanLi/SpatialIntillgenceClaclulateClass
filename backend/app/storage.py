"""SQLite 元数据 + 文件结果存储（按浏览器会话隔离）。"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing
from typing import Any

from .session import current_session, db_path, ensure_session, runs_dir

_lock = threading.Lock()
_schema_ready: set[str] = set()

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source TEXT,
    created_at TEXT,
    profile TEXT
);
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    dataset_id TEXT,
    dataset_name TEXT,
    algorithm_id TEXT,
    algorithm_name TEXT,
    task TEXT,
    params TEXT,
    config TEXT,
    summary TEXT,
    created_at TEXT,
    duration_ms INTEGER,
    result_path TEXT
);
CREATE INDEX IF NOT EXISTS idx_exp_created ON experiments(created_at DESC);
"""


def _conn() -> sqlite3.Connection:
    ensure_session()
    conn = sqlite3.connect(db_path())
    conn.row_factory = sqlite3.Row
    sid = current_session()
    if sid not in _schema_ready:
        conn.executescript(SCHEMA)
        conn.commit()
        with _lock:
            _schema_ready.add(sid)
    return conn


def init_db() -> None:
    with closing(_conn()) as conn:
        conn.commit()


def save_dataset_meta(meta: dict[str, Any]) -> None:
    with closing(_conn()) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO datasets (id, name, source, created_at, profile) VALUES (?,?,?,?,?)",
            (meta["id"], meta["name"], meta.get("source", ""), meta.get("created_at", ""),
             json.dumps(meta.get("profile", {}), ensure_ascii=False)),
        )
        conn.commit()


def list_datasets(limit: int = 50) -> list[dict[str, Any]]:
    with closing(_conn()) as conn:
        rows = conn.execute(
            "SELECT id, name, source, created_at, profile FROM datasets ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    out = []
    for r in rows:
        prof = json.loads(r["profile"] or "{}")
        out.append({
            "id": r["id"], "name": r["name"], "source": r["source"],
            "created_at": r["created_at"],
            "n_rows": prof.get("n_rows"), "n_cols": prof.get("n_cols"),
        })
    return out


def save_run(meta: dict[str, Any], result: dict[str, Any]) -> None:
    run_id = meta["id"]
    path = runs_dir() / f"{run_id}.json"
    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    with closing(_conn()) as conn:
        conn.execute(
            """INSERT OR REPLACE INTO experiments
               (id, dataset_id, dataset_name, algorithm_id, algorithm_name, task,
                params, config, summary, created_at, duration_ms, result_path)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                run_id, meta.get("dataset_id"), meta.get("dataset_name"),
                meta.get("algorithm_id"), meta.get("algorithm_name"), meta.get("task"),
                json.dumps(meta.get("params", {}), ensure_ascii=False),
                json.dumps(meta.get("config", {}), ensure_ascii=False),
                json.dumps(meta.get("summary", {}), ensure_ascii=False),
                meta.get("created_at"), int(meta.get("duration_ms", 0)), str(path),
            ),
        )
        conn.commit()


def list_runs(limit: int = 100) -> list[dict[str, Any]]:
    with closing(_conn()) as conn:
        rows = conn.execute(
            """SELECT id, dataset_name, algorithm_name, algorithm_id, task, params,
                      summary, created_at, duration_ms
               FROM experiments ORDER BY created_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    out = []
    for r in rows:
        out.append({
            "id": r["id"], "dataset_name": r["dataset_name"],
            "algorithm_name": r["algorithm_name"], "algorithm_id": r["algorithm_id"],
            "task": r["task"], "params": json.loads(r["params"] or "{}"),
            "summary": json.loads(r["summary"] or "{}"),
            "created_at": r["created_at"], "duration_ms": r["duration_ms"],
        })
    return out


def load_run_result(run_id: str) -> dict[str, Any] | None:
    path = runs_dir() / f"{run_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_result(result: dict[str, Any]) -> None:
    run_id = result.get("id")
    if not run_id:
        return
    (runs_dir() / f"{run_id}.json").write_text(
        json.dumps(result, ensure_ascii=False), encoding="utf-8"
    )


def get_run_meta(run_id: str) -> dict[str, Any] | None:
    with closing(_conn()) as conn:
        row = conn.execute("SELECT * FROM experiments WHERE id = ?", (run_id,)).fetchone()
    return dict(row) if row else None


def delete_run(run_id: str) -> bool:
    path = runs_dir() / f"{run_id}.json"
    if path.exists():
        path.unlink()
    with closing(_conn()) as conn:
        cur = conn.execute("DELETE FROM experiments WHERE id = ?", (run_id,))
        conn.commit()
    return cur.rowcount > 0
