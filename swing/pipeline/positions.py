"""Your positions file (``paths.positions_file``), maintained by you or via PUT /swing/positions.

Columns (``pipeline.positions_columns``): symbol, strategy (momentum | swing), qty, entry_date,
entry_price, stop, target, notes. ``stop`` / ``target`` may be blank (momentum holdings usually
have none). The file is validated strictly; a bad row is reported, never guessed.
"""
from __future__ import annotations

import io
import os
from datetime import date
from pathlib import Path

import pandas as pd

from swing.common.config import Config
from swing.common.symbols import normalize_symbol

STRATEGIES = {"momentum", "swing"}


class PositionsError(ValueError):
    """The positions file or payload is invalid."""


def _validate(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    cols = list(cfg["pipeline"]["positions_columns"])
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise PositionsError(f"positions: missing columns {missing}; expected {cols}")
    df = df[cols].copy()
    errors = []
    df["symbol"] = df["symbol"].astype(str).map(normalize_symbol)
    df["strategy"] = df["strategy"].astype(str).str.strip().str.lower()
    for i, r in df.iterrows():
        if r["strategy"] not in STRATEGIES:
            errors.append(f"row {i + 1}: strategy must be one of {sorted(STRATEGIES)}")
    for c in ("qty", "entry_price", "stop", "target"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad_qty = df["qty"].isna() | (df["qty"] <= 0) | (df["qty"] % 1 != 0)
    errors += [f"row {i + 1}: qty must be a positive whole number" for i in df.index[bad_qty]]
    errors += [f"row {i + 1}: entry_price must be positive" for i in df.index[~(df["entry_price"] > 0)]]
    try:
        df["entry_date"] = pd.to_datetime(df["entry_date"], format="%Y-%m-%d").dt.date
    except (ValueError, TypeError) as exc:
        errors.append(f"entry_date must be YYYY-MM-DD ({exc})")
    swing = df["strategy"] == "swing"
    errors += [f"row {i + 1}: swing positions need a stop below entry" for i in
               df.index[swing & ~(df["stop"] < df["entry_price"])]]
    if df["symbol"].duplicated().any():
        errors.append(f"duplicate symbols: {sorted(df.loc[df['symbol'].duplicated(), 'symbol'])}")
    if errors:
        raise PositionsError("; ".join(errors))
    df["qty"] = df["qty"].astype(int)
    df["notes"] = df["notes"].fillna("").astype(str)
    return df.reset_index(drop=True)


def load_positions(cfg: Config) -> pd.DataFrame:
    p = cfg.path("paths.positions_file")
    cols = list(cfg["pipeline"]["positions_columns"])
    if not p.exists():
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(p, dtype=str).fillna("")
    for c in ("stop", "target"):
        df[c] = df[c].replace("", None)
    return _validate(df, cfg)


def save_positions(cfg: Config, rows: list[dict]) -> pd.DataFrame:
    """Validate and atomically write the positions file."""
    cols = list(cfg["pipeline"]["positions_columns"])
    df = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    df = _validate(df, cfg) if len(df) else df
    p = cfg.path("paths.positions_file")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, p)
    return df
