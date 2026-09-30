"""Storage: Parquet for price series, SQLite for reference data and logs.

* ``ohlcv/<SYMBOL>.parquet`` (URL-encoded name), ``indices/<NAME>.parquet``,
  ``bhavcopy/<YEAR>.parquet``.
* Writes are atomic (temp file, then ``os.replace``).
* Merges are idempotent: the key is the date (plus symbol/series for
  bhavcopy) and the *new* row wins.

Everything lives under ``swing/storage`` and never touches the screener's cache.
"""
from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import pandas as pd

from swing.common.config import Config
from swing.common.symbols import filename_to_symbol, symbol_to_filename

SCHEMA = """
CREATE TABLE IF NOT EXISTS universe_membership (
    index_name TEXT NOT NULL, symbol TEXT NOT NULL,
    start_date TEXT NOT NULL, end_date TEXT,
    start_before_window INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (index_name, symbol, start_date));
CREATE TABLE IF NOT EXISTS symbols (
    symbol TEXT PRIMARY KEY, company_name TEXT, industry TEXT, isin TEXT,
    yahoo_available INTEGER, price_source TEXT, first_date TEXT, last_date TEXT,
    updated_at TEXT);
CREATE TABLE IF NOT EXISTS symbol_changes (
    old_symbol TEXT NOT NULL, new_symbol TEXT NOT NULL, change_date TEXT NOT NULL,
    company_name TEXT, PRIMARY KEY (old_symbol, new_symbol, change_date));
CREATE TABLE IF NOT EXISTS corporate_actions (
    symbol TEXT NOT NULL, ex_date TEXT NOT NULL, kind TEXT NOT NULL, ratio REAL,
    source TEXT NOT NULL, detail TEXT,
    PRIMARY KEY (symbol, ex_date, kind, source));
CREATE TABLE IF NOT EXISTS data_quality_issues (
    run_id TEXT NOT NULL, symbol TEXT, date TEXT, check_name TEXT NOT NULL,
    severity TEXT NOT NULL, detail TEXT);
CREATE INDEX IF NOT EXISTS idx_dq_run ON data_quality_issues(run_id);
CREATE TABLE IF NOT EXISTS update_log (
    run_id TEXT PRIMARY KEY, kind TEXT, started_at TEXT, finished_at TEXT,
    status TEXT, summary_json TEXT, failures_json TEXT);
CREATE TABLE IF NOT EXISTS results_calendar (
    symbol TEXT NOT NULL, meeting_date TEXT NOT NULL, purpose TEXT,
    announced_at TEXT, announced_at_estimated INTEGER NOT NULL DEFAULT 0, source TEXT,
    PRIMARY KEY (symbol, meeting_date));
CREATE TABLE IF NOT EXISTS fno_ban (
    date TEXT NOT NULL, symbol TEXT NOT NULL, PRIMARY KEY (date, symbol));
CREATE TABLE IF NOT EXISTS fno_ban_days (
    date TEXT PRIMARY KEY, n_symbols INTEGER, fetched_at TEXT);
CREATE TABLE IF NOT EXISTS fii_dii (
    date TEXT NOT NULL, category TEXT NOT NULL, buy_value REAL, sell_value REAL,
    net_value REAL, PRIMARY KEY (date, category));
CREATE TABLE IF NOT EXISTS nse_holidays (
    date TEXT PRIMARY KEY, description TEXT, source TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS bhavcopy_days (
    date TEXT PRIMARY KEY, format TEXT, n_rows INTEGER, fetched_at TEXT);
CREATE TABLE IF NOT EXISTS nse_index_days (
    date TEXT PRIMARY KEY, n_rows INTEGER, fetched_at TEXT);
CREATE TABLE IF NOT EXISTS non_sessions (
    date TEXT PRIMARY KEY, checked_at TEXT);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, status TEXT NOT NULL, params_json TEXT,
    created_at TEXT, started_at TEXT, finished_at TEXT, result_json TEXT, error TEXT);
"""

BHAV_KEY = ["date", "symbol", "series"]
NSE_INDEX_KEY = ["date", "index_name"]


def _iso(d: Any) -> Optional[str]:
    if d is None or (isinstance(d, float) and pd.isna(d)) or d is pd.NaT:
        return None
    if isinstance(d, (datetime, pd.Timestamp)):
        return d.date().isoformat()
    if isinstance(d, date):
        return d.isoformat()
    return str(d)


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def merge_frames(old: Optional[pd.DataFrame], new: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    """Union of ``old`` and ``new`` on ``key``; rows in ``new`` win. Sorted by key."""
    if old is None or old.empty:
        merged = new.copy()
    elif new is None or new.empty:
        merged = old.copy()
    else:
        cols = list(dict.fromkeys(list(old.columns) + list(new.columns)))
        merged = pd.concat([old.reindex(columns=cols), new.reindex(columns=cols)], ignore_index=True)
    merged = merged.drop_duplicates(key, keep="last").sort_values(key).reset_index(drop=True)
    return merged


class Store:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.ohlcv_dir = cfg.path("paths.ohlcv_dir")
        self.yahoo_dir = cfg.path("paths.ohlcv_yahoo_dir")
        self.index_dir = cfg.path("paths.index_dir")
        self.bhav_dir = cfg.path("paths.bhavcopy_dir")
        self.nse_index_dir = cfg.path("paths.nse_index_daily_dir")
        self.db_path = cfg.path("paths.sqlite_db")
        for d in (self.ohlcv_dir, self.yahoo_dir, self.index_dir, self.bhav_dir, self.nse_index_dir, self.db_path.parent):
            d.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    # ---------------------------------------------------------- sqlite
    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def query(self, sql: str, params: Iterable[Any] = ()) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query(sql, conn, params=list(params))

    def upsert(self, table: str, rows: list[dict[str, Any]]) -> int:
        """INSERT OR REPLACE rows (dicts with identical keys)."""
        if not rows:
            return 0
        cols = list(rows[0].keys())
        sql = f"INSERT OR REPLACE INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})"
        with self.connect() as conn:
            conn.executemany(sql, [[_iso(r[c]) if c.endswith("date") or c == "date" else r[c]
                                    for c in cols] for r in rows])
        return len(rows)

    def replace_table(self, table: str, rows: list[dict[str, Any]]) -> None:
        with self.connect() as conn:
            conn.execute(f"DELETE FROM {table}")
        self.upsert(table, rows)

    # ---------------------------------------------------------- stocks
    # kind="primary": the series every later phase uses (ohlcv/);
    # kind="yahoo": Yahoo's copy kept for cross-checks when NSE is primary (ohlcv_yahoo/).
    def _stock_dir(self, kind: str) -> Path:
        if kind == "primary":
            return self.ohlcv_dir
        if kind == "yahoo":
            return self.yahoo_dir
        raise ValueError(f"unknown stock store kind {kind!r}")

    def stock_path(self, symbol: str, kind: str = "primary") -> Path:
        return self._stock_dir(kind) / f"{symbol_to_filename(symbol)}.parquet"

    def read_stock(self, symbol: str, kind: str = "primary") -> Optional[pd.DataFrame]:
        p = self.stock_path(symbol, kind)
        return pd.read_parquet(p) if p.exists() else None

    def write_stock(self, symbol: str, frame: pd.DataFrame, kind: str = "primary") -> None:
        _atomic_write_parquet(frame.sort_values("date").reset_index(drop=True), self.stock_path(symbol, kind))

    def merge_stock(self, symbol: str, new: pd.DataFrame, kind: str = "primary") -> pd.DataFrame:
        merged = merge_frames(self.read_stock(symbol, kind), new, ["date"])
        self.write_stock(symbol, merged, kind)
        return merged

    def delete_stock(self, symbol: str, kind: str = "primary") -> None:
        self.stock_path(symbol, kind).unlink(missing_ok=True)

    def stock_symbols(self, kind: str = "primary") -> list[str]:
        return sorted(filename_to_symbol(p.stem) for p in self._stock_dir(kind).glob("*.parquet"))

    def last_stock_date(self, symbol: str, kind: str = "primary") -> Optional[pd.Timestamp]:
        df = self.read_stock(symbol, kind)
        return None if df is None or df.empty else pd.Timestamp(df["date"].max())

    # ---------------------------------------------------------- indices
    def index_path(self, name: str) -> Path:
        return self.index_dir / f"{symbol_to_filename(name)}.parquet"

    def read_index(self, name: str) -> Optional[pd.DataFrame]:
        p = self.index_path(name)
        return pd.read_parquet(p) if p.exists() else None

    def merge_index(self, name: str, new: pd.DataFrame) -> pd.DataFrame:
        merged = merge_frames(self.read_index(name), new, ["date"])
        _atomic_write_parquet(merged, self.index_path(name))
        return merged

    # ---------------------------------------------------------- per-year daily files
    @staticmethod
    def _append_yearly(directory: Path, rows: pd.DataFrame, key: list[str]) -> None:
        if rows.empty:
            return
        for year, g in rows.groupby(rows["date"].dt.year):
            p = directory / f"{int(year)}.parquet"
            old = pd.read_parquet(p) if p.exists() else None
            _atomic_write_parquet(merge_frames(old, g, key), p)

    @staticmethod
    def _read_yearly(directory: Path, col: str, values: Optional[list[str]], start: Optional[date],
                     end: Optional[date], empty_cols: list[str]) -> pd.DataFrame:
        years = sorted(int(p.stem) for p in directory.glob("*.parquet") if p.stem.isdigit())
        if start:
            years = [y for y in years if y >= start.year]
        if end:
            years = [y for y in years if y <= end.year]
        filters = [(col, "in", list(values))] if values else None
        frames = [pd.read_parquet(directory / f"{y}.parquet", filters=filters) for y in years]
        if not frames:
            return pd.DataFrame(columns=empty_cols)
        df = pd.concat(frames, ignore_index=True)
        if start:
            df = df[df["date"] >= pd.Timestamp(start)]
        if end:
            df = df[df["date"] <= pd.Timestamp(end)]
        return df.reset_index(drop=True)

    # ---------------------------------------------------------- bhavcopy
    def bhav_path(self, year: int) -> Path:
        return self.bhav_dir / f"{year}.parquet"

    def append_bhavcopy(self, rows: pd.DataFrame) -> None:
        """Merge bhavcopy rows (any number of days) into the per-year files."""
        self._append_yearly(self.bhav_dir, rows, BHAV_KEY)

    def read_bhavcopy(
        self, symbols: Optional[list[str]] = None, start: Optional[date] = None, end: Optional[date] = None
    ) -> pd.DataFrame:
        return self._read_yearly(self.bhav_dir, "symbol", symbols, start, end, ["date", "symbol", "series"])

    # ---------------------------------------------------------- NSE all-indices daily file
    def append_nse_index_daily(self, rows: pd.DataFrame) -> None:
        self._append_yearly(self.nse_index_dir, rows, NSE_INDEX_KEY)

    def read_nse_index_daily(
        self, names: Optional[list[str]] = None, start: Optional[date] = None, end: Optional[date] = None
    ) -> pd.DataFrame:
        return self._read_yearly(self.nse_index_dir, "index_name", names, start, end, ["date", "index_name", "close"])

    def bhavcopy_dates(self) -> set[date]:
        df = self.query("SELECT date FROM bhavcopy_days")
        return {date.fromisoformat(x) for x in df["date"]}

    def holiday_dates(self) -> set[date]:
        df = self.query("SELECT date FROM nse_holidays")
        return {date.fromisoformat(x) for x in df["date"]}

    def get_meta(self, key: str) -> Optional[str]:
        df = self.query("SELECT value FROM meta WHERE key = ?", (key,))
        return None if df.empty else str(df["value"].iloc[0])

    def set_meta(self, key: str, value: str) -> None:
        self.upsert("meta", [{"key": key, "value": value}])

    # ---------------------------------------------------------- logs
    def log_update(self, run_id: str, kind: str, started: datetime, finished: datetime,
                   status: str, summary: dict, failures: list) -> None:
        self.upsert("update_log", [{
            "run_id": run_id, "kind": kind, "started_at": started.isoformat(),
            "finished_at": finished.isoformat(), "status": status,
            "summary_json": json.dumps(summary, default=str),
            "failures_json": json.dumps(failures, default=str),
        }])
