"""SQLite-backed TTL cache for DataFrames and arbitrary objects."""
from __future__ import annotations

import pickle
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional


class CacheManager:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # ------------------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        schema = Path(__file__).parent / "schema.sql"
        with self._connect() as conn:
            conn.executescript(schema.read_text())

    # ------------------------------------------------------------------
    def get(self, key: str, ttl_hours: float) -> Optional[Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT data, fetched_at FROM cache WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        data_blob, fetched_at = row
        age_hours = (time.time() - fetched_at) / 3600
        if age_hours > ttl_hours:
            return None
        try:
            return pickle.loads(data_blob)
        except Exception:
            return None

    def set(self, key: str, data: Any, ttl_hours: float = 24.0) -> None:
        blob = pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO cache (key, data, fetched_at, ttl_hours) VALUES (?,?,?,?)",
                (key, blob, time.time(), ttl_hours),
            )

    def invalidate(self, key: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM cache WHERE key = ?", (key,))

    def clear_expired(self) -> int:
        cutoff = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM cache WHERE (? - fetched_at) / 3600 > ttl_hours", (cutoff,)
            )
            return cur.rowcount

    def stats(self) -> dict:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
            size_bytes = Path(self.db_path).stat().st_size if Path(self.db_path).exists() else 0
        return {"total_entries": total, "db_size_mb": round(size_bytes / 1e6, 2)}

    @staticmethod
    def make_key(*parts: str) -> str:
        return ":".join(str(p) for p in parts)
