"""Background jobs for long-running endpoints (status persisted in SQLite)."""
from __future__ import annotations

import json
import logging
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from typing import Any, Callable, Optional

from swing.common.timeutil import IST
from swing.data.store import Store

log = logging.getLogger("swing.jobs")


def _now() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


class JobRunner:
    def __init__(self, store: Store, workers: int) -> None:
        self.store = store
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="swing-job")
        self._futures: dict[str, Future] = {}
        with store.connect() as conn:  # jobs from a previous process can never finish
            conn.execute("UPDATE jobs SET status='interrupted', finished_at=? WHERE status IN ('queued','running')",
                         (_now(),))

    def submit(self, kind: str, fn: Callable[[], Any], params: Optional[dict] = None) -> str:
        job_id = uuid.uuid4().hex[:12]
        self.store.upsert("jobs", [{"id": job_id, "kind": kind, "status": "queued",
                                    "params_json": json.dumps(params or {}, default=str), "created_at": _now(),
                                    "started_at": None, "finished_at": None, "result_json": None, "error": None}])
        self._futures[job_id] = self._pool.submit(self._run, job_id, fn)
        return job_id

    def _run(self, job_id: str, fn: Callable[[], Any]) -> None:
        with self.store.connect() as conn:
            conn.execute("UPDATE jobs SET status='running', started_at=? WHERE id=?", (_now(), job_id))
        try:
            result = fn()
            with self.store.connect() as conn:
                conn.execute("UPDATE jobs SET status='done', finished_at=?, result_json=? WHERE id=?",
                             (_now(), json.dumps(result, default=str), job_id))
        except Exception as exc:
            log.exception("job %s failed", job_id)
            with self.store.connect() as conn:
                conn.execute("UPDATE jobs SET status='failed', finished_at=?, error=? WHERE id=?",
                             (_now(), f"{type(exc).__name__}: {exc}", job_id))

    def get(self, job_id: str) -> Optional[dict]:
        df = self.store.query("SELECT * FROM jobs WHERE id = ?", (job_id,))
        if df.empty:
            return None
        row = df.iloc[0].to_dict()
        row["params"] = json.loads(row.pop("params_json") or "{}")
        raw = row.pop("result_json")
        row["result"] = json.loads(raw) if raw else None
        return row

    def wait(self, job_id: str, timeout: Optional[float] = None) -> None:
        fut = self._futures.get(job_id)
        if fut is not None:
            fut.result(timeout=timeout)
