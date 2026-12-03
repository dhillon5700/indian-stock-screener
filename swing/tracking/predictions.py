"""Prediction store: every watchlist item and single-stock analysis is logged with its
timestamp and model version (None while no model is accepted) so Phase 7 can record the
actual outcome once the label window has passed."""
from __future__ import annotations

import json
from datetime import datetime
from typing import Optional

import pandas as pd

from swing.common.timeutil import IST

SCHEMA = """CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, source TEXT NOT NULL,
    model_version TEXT, signal_date TEXT NOT NULL, symbol TEXT NOT NULL, setup TEXT,
    p_win REAL, entry_ref REAL, stop REAL, target REAL, horizon_sessions INTEGER,
    status TEXT NOT NULL DEFAULT 'open', outcome_label INTEGER, outcome_r REAL, outcome_date TEXT,
    extra_json TEXT, UNIQUE (source, signal_date, symbol, setup))"""


def log_predictions(store, source: str, rows: list[dict], model_version: Optional[str], horizon: int) -> int:
    with store.connect() as conn:
        conn.execute(SCHEMA)
        n = 0
        for r in rows:
            cur = conn.execute(
                "INSERT OR IGNORE INTO predictions (created_at, source, model_version, signal_date, symbol, setup, "
                "p_win, entry_ref, stop, target, horizon_sessions, extra_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (datetime.now(IST).isoformat(timespec="seconds"), source, model_version, str(r["signal_date"]),
                 r["symbol"], r.get("setup"), r.get("p_win"), r.get("entry_ref"), r.get("stop"), r.get("target"),
                 horizon, json.dumps({k: v for k, v in r.items() if k not in
                                      ("signal_date", "symbol", "setup", "p_win", "entry_ref", "stop", "target")},
                                     default=str)))
            n += cur.rowcount
    return n


def read_predictions(store, status: Optional[str] = None) -> pd.DataFrame:
    with store.connect() as conn:
        conn.execute(SCHEMA)
    if status:
        return store.query("SELECT * FROM predictions WHERE status = ? ORDER BY signal_date", (status,))
    return store.query("SELECT * FROM predictions ORDER BY signal_date")
