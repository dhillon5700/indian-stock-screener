"""Model registry: versioned model artifacts with metadata (``storage/models/<version>/``)."""
from __future__ import annotations

import json
from datetime import datetime
from typing import Optional

import joblib
import pandas as pd

from swing.common.config import Config
from swing.common.timeutil import IST

SCHEMA = """CREATE TABLE IF NOT EXISTS models (
    version TEXT PRIMARY KEY, created_at TEXT, status TEXT, metadata_json TEXT, path TEXT)"""


def _ensure(store) -> None:
    with store.connect() as conn:
        conn.execute(SCHEMA)


def save_model(store, cfg: Config, bundle: dict, metadata: dict, status: str = "candidate") -> str:
    _ensure(store)
    n = int(store.query("SELECT COUNT(*) AS n FROM models")["n"].iloc[0]) + 1
    version = f"v{n}_{datetime.now(IST).strftime('%Y%m%d')}"
    d = cfg.path("paths.models_dir") / version
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, d / "model.joblib")
    meta = metadata | {"version": version, "created_at": datetime.now(IST).isoformat(timespec="seconds"),
                       "status": status}
    (d / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    with store.connect() as conn:
        conn.execute("INSERT INTO models VALUES (?,?,?,?,?)",
                     (version, meta["created_at"], status, json.dumps(meta, default=str), str(d)))
    return version


def list_models(store) -> list[dict]:
    _ensure(store)
    df = store.query("SELECT version, created_at, status, metadata_json FROM models ORDER BY created_at DESC")
    return [{"version": r.version, "created_at": r.created_at, "status": r.status,
             "metadata": json.loads(r.metadata_json)} for r in df.itertuples(index=False)]


def load_model(store, version: Optional[str] = None) -> Optional[tuple[dict, dict]]:
    """Load ``version`` (default: the champion) -> (bundle, metadata)."""
    _ensure(store)
    q = ("SELECT path, metadata_json FROM models WHERE version = ?", (version,)) if version else \
        ("SELECT path, metadata_json FROM models WHERE status = 'champion' ORDER BY created_at DESC LIMIT 1", ())
    df = store.query(*q)
    if df.empty:
        return None
    return joblib.load(f"{df['path'].iloc[0]}/model.joblib"), json.loads(df["metadata_json"].iloc[0])


def set_status(store, version: str, status: str) -> None:
    _ensure(store)
    with store.connect() as conn:
        conn.execute("UPDATE models SET status = ? WHERE version = ?", (status, version))
