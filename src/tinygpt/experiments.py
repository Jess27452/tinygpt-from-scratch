"""Persistent SQLite experiment history for the web laboratory."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4


class ExperimentStore:
    """Small thread-safe repository for generation and analysis runs."""

    def __init__(self, path: str | Path = "artifacts/experiments.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._lock, closing(self._connect()) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    duration_ms REAL NOT NULL
                )
                """
            )
            connection.commit()

    def record(
        self,
        kind: str,
        request: dict[str, Any],
        result: dict[str, Any],
        duration_ms: float,
    ) -> str:
        experiment_id = uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock, closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO experiments
                    (id, kind, created_at, request_json, result_json, duration_ms)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    experiment_id,
                    kind,
                    created_at,
                    json.dumps(request, ensure_ascii=False),
                    json.dumps(result, ensure_ascii=False),
                    duration_ms,
                ),
            )
            connection.commit()
        return experiment_id

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 200))
        with self._lock, closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT id, kind, created_at, request_json, result_json, duration_ms
                FROM experiments
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "kind": row["kind"],
                "created_at": row["created_at"],
                "request": json.loads(row["request_json"]),
                "result": json.loads(row["result_json"]),
                "duration_ms": row["duration_ms"],
            }
            for row in rows
        ]

    def clear(self) -> None:
        with self._lock, closing(self._connect()) as connection:
            connection.execute("DELETE FROM experiments")
            connection.commit()
