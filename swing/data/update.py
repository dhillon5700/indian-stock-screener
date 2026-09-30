"""Incremental data update orchestration.

Rules (see README "Incremental update rules"):

* Only the latest *completed* session is fetched (16:30 IST rule).
* Stocks: fetch from the last stored date, re-fetching it as an overlap. If the
  overlap bar moved > ``update.overlap_change_threshold`` or the new chunk
  contains a split, re-download that symbol's full history (re-adjusts old bars).
* Each step logs and continues on failure; every failure is listed in the
  summary and in ``update_log``. If yfinance is down, those symbols are retried
  next run — they are *not* switched to bhavcopy.
* Stocks Yahoo does not have (usually delisted) are built from stored bhavcopy.
* A bhavcopy 404 for a date older than ``calendar.holiday_404_min_age_days`` is
  recorded as a holiday and never requested again.
"""
from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Callable, Iterator, Optional

import pandas as pd

from swing.common.config import Config
from swing.common.timeutil import IST, now_ist
from swing.data import nse_misc
from swing.data.calendar import TradingCalendar
from swing.data.corporate_actions import ACTION_COLUMNS
from swing.data.nse_http import NSEHttp, NotFound, SourceError
from swing.data.quality import run_quality
from swing.data.sources.base import DataSource, INDEX_COLUMNS, STOCK_COLUMNS
from swing.data.sources.bhavcopy_source import BhavcopySource, download_bhavcopy
from swing.data.store import Store
from swing.data.universe import (
    ChangeLogError, build_membership, load_change_log, make_canonicalizer, price_universe,
    survivorship_status,
)

log = logging.getLogger("swing.data.update")


def load_extra_symbol_changes(cfg: Config) -> pd.DataFrame:
    """Renames missing from NSE's symbolchange.csv (hand-maintained, each with its NSE circular)."""
    path = cfg.path("paths.symbol_changes_extra_csv")
    df = pd.read_csv(path, dtype=str, comment="#").fillna("")
    df["change_date"] = pd.to_datetime(df["change_date"], format="%Y-%m-%d").dt.date
    return df[["company_name", "old_symbol", "new_symbol", "change_date"]]


class UpdateLockedError(RuntimeError):
    """Another update is already running."""


@dataclass
class UpdateOptions:
    bhavcopy_full: bool = False
    symbols: Optional[list[str]] = None     # restrict stock downloads (smoke tests)
    now: Optional[datetime] = None          # injected clock (tests)
    run_quality: bool = True


@dataclass
class _Run:
    run_id: str
    started: datetime
    steps: dict = field(default_factory=dict)
    failures: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)


@contextmanager
def _lock(store: Store) -> Iterator[None]:
    path = store.db_path.parent / "update.lock"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        age = time.time() - path.stat().st_mtime
        if age < 6 * 3600:
            raise UpdateLockedError(f"an update is already running (lock {path}, {age/60:.0f} min old)")
        log.warning("removing stale update lock (%.1f h old)", age / 3600)
        path.unlink()
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        yield
    finally:
        path.unlink(missing_ok=True)


class Updater:
    def __init__(
        self,
        cfg: Config,
        store: Store,
        http: NSEHttp,
        stock_source: DataSource,
        index_source: DataSource,
        clock: Callable[[], datetime] = now_ist,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.http = http
        self.stocks = stock_source
        self.indices = index_source
        self.clock = clock
        self.window_start: date = pd.Timestamp(cfg["history"]["start_date"]).date()

    # ------------------------------------------------------------------ helpers
    def _step(self, run: _Run, name: str, fn: Callable[[], object]) -> object:
        t0 = time.monotonic()
        try:
            detail = fn()
            run.steps[name] = {"status": "ok", "seconds": round(time.monotonic() - t0, 1), "detail": detail}
            return detail
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            log.exception("update step %s failed", name)
            run.steps[name] = {"status": "failed", "seconds": round(time.monotonic() - t0, 1), "detail": msg}
            run.failures.append({"step": name, "error": msg})
            return None

    # ------------------------------------------------------------------ run
    def run(self, opts: Optional[UpdateOptions] = None) -> dict:
        opts = opts or UpdateOptions()
        now = opts.now or self.clock()
        if now.tzinfo is None:
            now = now.replace(tzinfo=IST)
        with _lock(self.store):
            return self._run(opts, now)

    def _run(self, opts: UpdateOptions, now: datetime) -> dict:
        run = _Run(run_id=now.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6], started=datetime.now(IST))
        today = now.date()
        log.info("update %s starting (bhavcopy_full=%s)", run.run_id, opts.bhavcopy_full)

        self._step(run, "holidays", self._update_holidays)
        cal = TradingCalendar.from_store(self.store, self.cfg)
        latest = cal.latest_completed_session(now)
        run.counts["latest_session"] = str(latest)

        self._today = today
        current = self._step(run, "reference", lambda: self._update_reference(today)) or {}
        self._membership = None
        self._step(run, "universe", lambda: self._update_universe(current))
        membership = self._membership
        status = survivorship_status(self.cfg, self._change_log_or_none())
        if status["warning"]:
            log.warning(status["warning"])

        self._step(run, "indices", lambda: self._update_indices(latest))
        cal = TradingCalendar.from_store(self.store, self.cfg)

        if membership is not None and not membership.empty:
            universe = price_universe(membership, self.cfg, self.window_start)
        else:
            universe = sorted(set(current.get(self.cfg["universe"]["base_index"], [])))
        if opts.symbols:
            universe = [s for s in opts.symbols]
        run.counts["price_universe"] = len(universe)

        nse_primary = self.cfg["sources"]["primary_ohlcv"] == "nse"
        yahoo_kind = "yahoo" if nse_primary else "primary"
        stock_detail = self._step(run, "yahoo_prices" if nse_primary else "stocks",
                                  lambda: self._update_stocks(universe, latest, yahoo_kind)) or {}
        # NSE primary needs the whole bhavcopy history; Yahoo primary only the recent window
        self._step(run, "bhavcopy", lambda: self._update_bhavcopy(cal, latest, today, opts.bhavcopy_full or nse_primary))
        cal = TradingCalendar.from_store(self.store, self.cfg)          # picks up weekend special sessions
        self._step(run, "nse_indices", lambda: self._update_nse_indices(cal, latest, opts.bhavcopy_full))
        collect = self.cfg["update"]["collect"]
        if collect["corporate_actions"]:
            self._step(run, "corporate_actions", lambda: self._update_corporate_actions(today))
        if nse_primary:
            self._step(run, "stocks", lambda: self._build_primary_from_nse(universe, latest))
        else:
            missing = stock_detail.get("not_on_yahoo", []) if isinstance(stock_detail, dict) else []
            if self.cfg["update"]["repair_split_mismatches"]:
                self._step(run, "split_repairs", self._repair_split_mismatches)
            self._step(run, "bhavcopy_histories", lambda: self._build_from_bhavcopy(missing, latest))
        if collect["results_calendar"]:
            self._step(run, "results_calendar", lambda: self._update_results(today, cal))
        if collect["fno_ban"]:
            self._step(run, "fno_ban", lambda: self._update_fno_ban(cal, latest, opts.bhavcopy_full))
        if collect["fii_dii"]:
            self._step(run, "fii_dii", self._update_fii_dii)

        if opts.run_quality:
            base = self.cfg["universe"]["base_index"]
            cur = set(current.get(base, [])) if not opts.symbols else set(opts.symbols)
            if membership is None:
                membership = pd.DataFrame(columns=["index_name", "symbol", "start_date", "end_date", "start_before_window"])
            self._step(run, "quality", lambda: run_quality(
                self.cfg, self.store, cal, membership, run.run_id, latest, cur,
                extra={"survivorship_warning": status["warning"]}).summary)

        finished = datetime.now(IST)
        summary = {
            "run_id": run.run_id,
            "started_at": run.started.isoformat(timespec="seconds"),
            "finished_at": finished.isoformat(timespec="seconds"),
            "duration_seconds": round((finished - run.started).total_seconds(), 1),
            "latest_session": str(latest),
            "status": "ok" if not run.failures else "partial",
            "steps": run.steps,
            "failures": run.failures,
            "counts": run.counts,
            "survivorship": status,
            "nse_requests": self.http.requests_made,
        }
        self.store.log_update(run.run_id, "update", run.started, finished, summary["status"], summary, run.failures)
        log.info("update %s finished: %s in %.0fs, %d failure(s)", run.run_id, summary["status"],
                 summary["duration_seconds"], len(run.failures))
        return summary

    def _change_log_or_none(self) -> Optional[pd.DataFrame]:
        try:
            return load_change_log(self.cfg.path("paths.index_changes_csv"), list(self.cfg["universe"]["indices"]))
        except ChangeLogError:
            return None

    # ------------------------------------------------------------------ steps
    def _update_holidays(self) -> dict:
        content = self.http.fetch(self.cfg["sources"]["nse"]["urls"]["holidays"], api=True)
        df = nse_misc.parse_holidays(content)
        self.store.upsert("nse_holidays", [
            {"date": r.date, "description": r.description, "source": "nse_api"} for r in df.itertuples(index=False)])
        return {"holidays": len(df)}

    def _update_reference(self, today: date) -> dict[str, list[str]]:
        current: dict[str, list[str]] = {}
        meta_rows = {}
        prefixes = tuple(self.cfg["universe"]["placeholder_symbol_prefixes"])
        for index in self.cfg["universe"]["indices"]:
            df = nse_misc.fetch_constituents(self.cfg, self.http, index, today)
            placeholders = df["symbol"].str.startswith(prefixes)
            if placeholders.any():
                log.info("%s: ignoring placeholder symbols %s", index, df.loc[placeholders, "symbol"].tolist())
            df = df[~placeholders]
            current[index] = df["symbol"].tolist()
            for r in df.itertuples(index=False):
                meta_rows[r.symbol] = {"symbol": r.symbol, "company_name": r.company_name,
                                       "industry": r.industry, "isin": r.isin}
        existing = self.store.query("SELECT * FROM symbols")
        ex = existing.set_index("symbol").to_dict("index") if not existing.empty else {}
        rows = []
        for sym, m in meta_rows.items():
            e = ex.get(sym, {})
            rows.append({**m, "yahoo_available": e.get("yahoo_available"), "price_source": e.get("price_source"),
                         "first_date": e.get("first_date"), "last_date": e.get("last_date"),
                         "updated_at": datetime.now(IST).isoformat(timespec="seconds")})
        self.store.upsert("symbols", rows)
        changes = nse_misc.fetch_symbol_changes(self.cfg, self.http, today)
        extra = load_extra_symbol_changes(self.cfg)
        changes = pd.concat([changes, extra], ignore_index=True).drop_duplicates(
            ["old_symbol", "new_symbol", "change_date"])
        self.store.replace_table("symbol_changes", changes[["old_symbol", "new_symbol", "change_date", "company_name"]]
                                 .to_dict("records"))
        return current

    def _symbol_changes(self) -> pd.DataFrame:
        return self.store.query("SELECT old_symbol, new_symbol, change_date FROM symbol_changes")

    def _update_universe(self, current: dict[str, list[str]]) -> pd.DataFrame:
        if not current:
            raise SourceError("no current constituent lists available")
        change_log = load_change_log(self.cfg.path("paths.index_changes_csv"), list(self.cfg["universe"]["indices"]))
        canon = make_canonicalizer(self._symbol_changes())
        membership = build_membership(current, change_log, self.window_start, canon, current_as_of=self._today)
        self.store.replace_table("universe_membership", membership.to_dict("records"))
        self._membership = membership
        return {"intervals": len(membership), "changes_applied": len(change_log),
                "by_index": {k: int(v) for k, v in membership["index_name"].value_counts().items()}}

    def _update_indices(self, latest: date) -> dict:
        ok, dropped = [], []
        specs = self.cfg["sources"]["indices"]
        for name in [n for n in specs if specs[n]["primary"] == "yahoo"]:
            old = self.store.read_index(name)
            start = self.window_start if old is None or old.empty else pd.Timestamp(old["date"].max()).date()
            if old is not None and not old.empty and start >= latest:
                ok.append(name)
                continue
            df = self.indices.fetch_index(name, start, latest)
            if df.empty:
                if old is None or old.empty:
                    dropped.append(name)
                    log.warning("index %s unavailable from %s; dropped", name, self.indices.name)
                continue
            df = df[pd.to_datetime(df["date"]) <= pd.Timestamp(latest)]
            self.store.merge_index(name, df)
            ok.append(name)
        if "nifty50" in dropped:
            raise SourceError("Nifty 50 index unavailable (needed for the trading calendar)")
        return {"ok": ok, "dropped": dropped}

    # ---- stocks
    def _update_stocks(self, universe: list[str], latest: date, kind: str = "primary") -> dict:
        """Yahoo download with the incremental rules. ``kind="yahoo"`` fills the cross-check
        store (NSE primary); ``kind="primary"`` is the original Yahoo-primary behaviour."""
        thr = float(self.cfg["update"]["overlap_change_threshold"])
        new_syms, by_start, up_to_date = [], {}, 0
        stored: dict[str, pd.DataFrame] = {}
        known_missing = set(self.store.query("SELECT symbol FROM symbols WHERE yahoo_available = 0")["symbol"])
        for sym in universe:
            if sym in known_missing:
                continue  # Yahoo lacks it (usually delisted); built from bhavcopy instead
            old = self.store.read_stock(sym, kind)
            if old is None or old.empty or not (old["source"] == "yfinance").any():
                if kind == "primary" and old is not None and not old.empty and (old["source"] == "bhavcopy").all():
                    continue  # bhavcopy-built (not on Yahoo); refreshed from bhavcopy
                new_syms.append(sym)
                continue
            last = pd.Timestamp(old["date"].max()).date()
            if last >= latest:
                up_to_date += 1
                continue
            stored[sym] = old
            by_start.setdefault(last, []).append(sym)

        full_refetch: list[str] = []
        fetched_incr = 0
        for start, syms in sorted(by_start.items()):
            got = self.stocks.fetch_ohlcv(syms, start, latest)
            for sym in syms:
                chunk = got.get(sym)
                if chunk is None or chunk.empty:
                    continue
                chunk = chunk[pd.to_datetime(chunk["date"]) <= pd.Timestamp(latest)]
                old = stored[sym]
                if self._needs_full_refetch(old, chunk, start, thr):
                    full_refetch.append(sym)
                    continue
                merged = self.store.merge_stock(sym, chunk, kind)
                self._record_yahoo(sym, merged, kind)
                fetched_incr += 1

        full = new_syms + full_refetch
        got_full = self.stocks.fetch_ohlcv(full, self.window_start, latest) if full else {}
        not_on_yahoo = []
        for sym in full:
            frame = got_full.get(sym)
            if frame is None or frame.empty:
                if sym in new_syms:
                    not_on_yahoo.append(sym)
                continue
            frame = frame[pd.to_datetime(frame["date"]) <= pd.Timestamp(latest)]
            self.store.write_stock(sym, frame.reset_index(drop=True), kind)  # replace: re-adjusted history
            self._record_yahoo(sym, frame, kind)
        for sym in not_on_yahoo:
            if kind == "primary":
                self._record_symbol(sym, None, None, False)
            else:
                self._set_yahoo_available(sym, False)
        behind = [s for s in universe if s not in known_missing and s not in not_on_yahoo
                  and (self.store.last_stock_date(s, kind) or pd.Timestamp.min) < pd.Timestamp(latest)]
        if behind:
            log.warning("Yahoo has not published %s for %d symbol(s) yet; they will be picked up next run",
                        latest, len(behind))
        return {"new": len(new_syms), "incremental": fetched_incr, "full_refetch": full_refetch,
                "up_to_date": up_to_date, "not_on_yahoo": not_on_yahoo, "behind_latest": behind}

    @staticmethod
    def _needs_full_refetch(old: pd.DataFrame, chunk: pd.DataFrame, overlap: date, thr: float) -> bool:
        ts = pd.Timestamp(overlap)
        new_rows = chunk[pd.to_datetime(chunk["date"]) > ts]
        if (new_rows["split_ratio"].astype(float) != 1.0).any():
            return True
        o = old[pd.to_datetime(old["date"]) == ts]
        n = chunk[pd.to_datetime(chunk["date"]) == ts]
        if o.empty or n.empty:
            return False
        oc, nc = float(o["close"].iloc[0]), float(n["close"].iloc[0])
        return oc > 0 and abs(nc - oc) / oc > thr

    def _record_yahoo(self, sym: str, frame: pd.DataFrame, kind: str) -> None:
        if kind == "primary":
            self._record_symbol(sym, frame, "yfinance", True)
        else:
            self._set_yahoo_available(sym, True)

    def _set_yahoo_available(self, sym: str, on_yahoo: bool) -> None:
        with self.store.connect() as conn:
            conn.execute("INSERT OR IGNORE INTO symbols (symbol) VALUES (?)", (sym,))
            conn.execute("UPDATE symbols SET yahoo_available=? WHERE symbol=?", (int(on_yahoo), sym))

    def _record_symbol(self, sym: str, frame: Optional[pd.DataFrame], source: Optional[str], on_yahoo: bool) -> None:
        with self.store.connect() as conn:
            conn.execute("INSERT OR IGNORE INTO symbols (symbol) VALUES (?)", (sym,))
            conn.execute(
                "UPDATE symbols SET yahoo_available=?, price_source=?, first_date=?, last_date=?, updated_at=? WHERE symbol=?",
                (int(on_yahoo), source,
                 None if frame is None or frame.empty else str(pd.Timestamp(frame["date"].min()).date()),
                 None if frame is None or frame.empty else str(pd.Timestamp(frame["date"].max()).date()),
                 datetime.now(IST).isoformat(timespec="seconds"), sym))

    # ---- bhavcopy
    def _update_bhavcopy(self, cal: TradingCalendar, latest: date, today: date, full: bool) -> dict:
        n_recent = int(self.cfg["update"]["bhavcopy_recent_sessions"])
        start = self.window_start if full else cal.add_sessions(latest, -(n_recent - 1))
        have = self.store.bhavcopy_dates()
        holidays = self.store.holiday_dates()
        non_sessions = {date.fromisoformat(x) for x in self.store.query("SELECT date FROM non_sessions")["date"]}
        min_age = int(self.cfg["calendar"]["holiday_404_min_age_days"])
        # weekends too: NSE holds special sessions on some (Muhurat, Budget-day Saturdays, DR drills)
        weekends = {start + timedelta(days=i) for i in range((latest - start).days + 1)}
        weekends = {d for d in weekends if d.weekday() >= 5}
        candidates = set(cal.sessions_between(start, latest)) | weekends
        todo = sorted(d for d in candidates if d not in have and d not in holidays and d not in non_sessions)
        buffer: list[pd.DataFrame] = []
        got, new_holidays, pending, specials = 0, [], [], []

        def flush() -> None:
            if buffer:
                self.store.append_bhavcopy(pd.concat(buffer, ignore_index=True))
                buffer.clear()

        for d in todo:
            weekend = d.weekday() >= 5
            df = download_bhavcopy(self.cfg, self.http, d, primary_only=weekend)
            if df is None:
                if (today - d).days > min_age:
                    if weekend:
                        self.store.upsert("non_sessions", [{"date": d, "checked_at": datetime.now(IST).isoformat(timespec="seconds")}])
                    else:
                        self.store.upsert("nse_holidays", [{"date": d, "description": "no bhavcopy (404)", "source": "bhavcopy_404"}])
                        new_holidays.append(str(d))
                elif not weekend:
                    pending.append(str(d))
                continue
            if weekend:
                specials.append(str(d))
            buffer.append(df)
            self.store.upsert("bhavcopy_days", [{"date": d, "format": df["format"].iloc[0] if len(df) else None,
                                                 "n_rows": len(df), "fetched_at": datetime.now(IST).isoformat(timespec="seconds")}])
            got += 1
            if len(buffer) >= 50:
                flush()
        flush()
        return {"requested": len(todo), "stored": got, "weekend_sessions_found": specials,
                "holidays_found": new_holidays, "not_yet_published": pending}

    def _update_nse_indices(self, cal: TradingCalendar, latest: date, full: bool) -> dict:
        """NSE's daily all-indices file: stores every configured index's row per day, then
        builds the ``primary: nse`` index series from those rows."""
        specs = self.cfg["sources"]["indices"]
        wanted = {specs[n]["nse_name"]: n for n in specs}
        n_recent = int(self.cfg["update"]["bhavcopy_recent_sessions"])
        start = self.window_start if full else cal.add_sessions(latest, -(n_recent - 1))
        have = set(self.store.query("SELECT date FROM nse_index_days")["date"])
        holidays = self.store.holiday_dates()
        todo = [d for d in cal.sessions_between(start, latest) if d.isoformat() not in have and d not in holidays]
        buffer, got, missing = [], 0, []
        for d in todo:
            url, key = nse_misc.index_close_all_url(self.cfg, d)
            try:
                df = nse_misc.parse_index_close_all(self.http.fetch(url, cache_key=key))
            except NotFound:
                missing.append(str(d))
                continue
            df = df[df["index_name"].isin(list(wanted))]
            buffer.append(df)
            self.store.upsert("nse_index_days", [{"date": d, "n_rows": len(df),
                                                  "fetched_at": datetime.now(IST).isoformat(timespec="seconds")}])
            got += 1
            if len(buffer) >= 100:
                self.store.append_nse_index_daily(pd.concat(buffer, ignore_index=True))
                buffer.clear()
        if buffer:
            self.store.append_nse_index_daily(pd.concat(buffer, ignore_index=True))
        built = {}
        for name in [n for n in specs if specs[n]["primary"] == "nse"]:
            rows = self.store.read_nse_index_daily([specs[name]["nse_name"]])
            if rows.empty:
                continue
            frame = rows.sort_values("date").assign(source="nse")
            for c in ("open", "high", "low"):
                frame[c] = frame[c].where(frame[c] > 0, frame["close"])
            frame["volume"] = frame["volume"].fillna(0.0)
            self.store.merge_index(name, frame[INDEX_COLUMNS].reset_index(drop=True))
            built[name] = int(len(frame))
        return {"requested": len(todo), "stored": got, "not_found": missing, "sessions_per_index": built}

    def _aliases(self) -> dict[str, list[str]]:
        """canonical symbol -> every symbol it traded under (for bhavcopy lookups)."""
        changes = self._symbol_changes()
        canon = make_canonicalizer(changes)
        out: dict[str, set[str]] = {}
        for r in changes.itertuples(index=False):
            c = canon(r.old_symbol, pd.Timestamp(r.change_date).date() - timedelta(days=1))
            out.setdefault(c, {c}).add(r.old_symbol)
        return {k: sorted(v) for k, v in out.items()}

    def _build_primary_from_nse(self, universe: list[str], latest: date) -> dict:
        """NSE-primary mode: every universe symbol from bhavcopy + NSE split/bonus announcements.
        A symbol with no NSE rows falls back to its Yahoo copy (reported)."""
        res = self._frames_from_bhavcopy(sorted(set(universe)), latest)
        fallback = []
        for sym in res["no_bhavcopy"]:
            y = self.store.read_stock(sym, "yahoo")
            if y is not None and not y.empty:
                self.store.write_stock(sym, y)
                self._record_symbol(sym, y, "yfinance_fallback", True)
                fallback.append(sym)
        if fallback:
            log.warning("%d symbol(s) have no NSE bhavcopy rows; using Yahoo: %s", len(fallback), fallback[:20])
        stale = self.store.query("SELECT symbol FROM symbols WHERE price_source IN ('yfinance', 'bhavcopy_repaired', 'bhavcopy')")
        return {"built": len(res["built"]), "yahoo_fallback": fallback,
                "no_data": [s for s in res["no_bhavcopy"] if s not in fallback],
                "relabelled_from_old_sources": int(len(set(stale["symbol"]) & set(res["built"])))}

    def _build_from_bhavcopy(self, missing: list[str], latest: date) -> dict:
        """Yahoo-primary mode: stocks Yahoo lacks (and repaired ones) from bhavcopy."""
        prev = self.store.query("SELECT symbol FROM symbols WHERE yahoo_available = 0")
        targets = sorted(set(missing) | set(prev["symbol"]))
        if not targets:
            return {"built": [], "no_bhavcopy": []}
        res = self._frames_from_bhavcopy(targets, latest, label=None)
        if res["no_bhavcopy"]:
            log.warning("%d symbol(s) not on Yahoo and no stored bhavcopy (run --bhavcopy-full): %s",
                        len(res["no_bhavcopy"]), res["no_bhavcopy"][:20])
        return res

    def _frames_from_bhavcopy(self, targets: list[str], latest: date, label: Optional[str] = "nse") -> dict:
        """Build and store primary frames for ``targets``. ``label=None`` keeps the Yahoo-mode
        labels (bhavcopy / bhavcopy_repaired)."""
        aliases = self._aliases()
        canon = make_canonicalizer(self._symbol_changes())
        lookup = sorted({a for t in targets for a in aliases.get(t, [t])})

        def loader(symbols, start, end):
            rows = self.store.read_bhavcopy(lookup, start, end)
            if rows.empty:
                return rows
            rows = rows.copy()
            rows["symbol"] = [canon(s, pd.Timestamp(d).date()) for s, d in zip(rows["symbol"], rows["date"])]
            return rows[rows["symbol"].isin(targets)]

        announced = self._announced_splits()

        def actions_loader(sym: str) -> pd.DataFrame:
            return announced[announced["symbol"] == sym]

        src = BhavcopySource(self.cfg, loader, actions_loader)
        frames = src.fetch_ohlcv(targets, self.window_start, latest)
        prev = self.store.query("SELECT symbol, price_source, yahoo_available FROM symbols").set_index("symbol")
        built, none = [], []
        for sym in targets:
            f = frames.get(sym)
            if f is None or f.empty:
                none.append(sym)
                continue
            f = f[pd.to_datetime(f["date"]) <= pd.Timestamp(latest)]
            if label is None:
                src_label = ("bhavcopy_repaired" if sym in prev.index and prev.at[sym, "price_source"] == "bhavcopy_repaired"
                             else "bhavcopy")
                on_yahoo = False
            else:
                f = f.assign(source=label)
                src_label = label
                on_yahoo = bool(sym in prev.index and prev.at[sym, "yahoo_available"] == 1)
            self.store.write_stock(sym, f)
            self._record_symbol(sym, f, src_label, on_yahoo)
            built.append(sym)
        return {"built": built, "no_bhavcopy": none}

    def _announced_splits(self) -> pd.DataFrame:
        """NSE split/bonus announcements with symbols canonicalised to today's symbol."""
        canon = make_canonicalizer(self._symbol_changes())
        ann = self.store.query("SELECT symbol, ex_date, ratio FROM corporate_actions "
                               "WHERE source IN ('nse_announcement', 'override') AND kind IN ('split', 'bonus')")
        ann["symbol"] = [canon(s, pd.Timestamp(d).date() - timedelta(days=1))
                         for s, d in zip(ann["symbol"], ann["ex_date"])]
        return ann

    def _repair_split_mismatches(self) -> dict:
        from swing.data.repair import find_mismatches, try_repair

        tol = float(self.cfg["quality"]["crosscheck_ratio_tolerance"])
        announced = self._announced_splits()
        aliases = self._aliases()
        canon = make_canonicalizer(self._symbol_changes())
        repaired, refused = {}, {}
        for sym in sorted(set(announced["symbol"])):
            frame = self.store.read_stock(sym)
            if frame is None or frame.empty or not (frame["source"] == "yfinance").all():
                continue
            mism = find_mismatches(frame, announced, sym, tol)
            if not mism:
                continue
            rows = self.store.read_bhavcopy(aliases.get(sym, [sym]))
            if not rows.empty:
                rows = rows.assign(symbol=[canon(s, pd.Timestamp(d).date()) for s, d in zip(rows["symbol"], rows["date"])])
                rows = rows[rows["symbol"] == sym]
            fixed, reason = try_repair(sym, frame, rows, announced, mism, self.cfg)
            if fixed is None:
                refused[sym] = reason
                log.warning("split mismatch in %s not repaired: %s", sym, reason)
                continue
            self.store.write_stock(sym, fixed)
            self._record_symbol(sym, fixed, "bhavcopy_repaired", False)
            repaired[sym] = reason
            log.warning("repaired %s: %s", sym, reason)
        return {"repaired": repaired, "not_repaired": refused}

    # ---- reference data
    # bump a version when a backfilled dataset gains new content (e.g. demergers added in v2)
    _BACKFILL_VERSIONS = {"corporate_actions": "v3", "results_calendar": "v1"}   # v3: arrangement + rights

    def _api_backfill_start(self, dataset: str, today: date) -> tuple[date, Optional[str]]:
        """Full backfill from ``history.start_date`` until it has completed once for this
        dataset version and window; afterwards only ``reference_lookback_days``."""
        marker = f"{self._BACKFILL_VERSIONS[dataset]}:{self.window_start}"
        if self.store.get_meta(f"backfill:{dataset}") != marker:
            return self.window_start, marker
        return today - timedelta(days=int(self.cfg["update"]["reference_lookback_days"])), None

    def _update_corporate_actions(self, today: date) -> dict:
        start, marker = self._api_backfill_start("corporate_actions", today)
        nse = self.cfg["sources"]["nse"]
        excl = list(self.cfg["update"]["corporate_action_exclude_keywords"])
        n = 0
        for s, e in nse_misc.date_windows(start, today + timedelta(days=60), int(nse["api_window_days"])):
            content = self.http.fetch(nse_misc.api_range_url(nse["urls"]["corporate_actions"], s, e), api=True)
            df = nse_misc.parse_corporate_actions(content, excl)
            df["ratio"] = df["ratio"].astype(object).where(df["ratio"].notna(), None)
            n += self.store.upsert("corporate_actions", df[ACTION_COLUMNS].to_dict("records"))
        ovr = pd.read_csv(self.cfg.path("paths.corporate_action_overrides_csv"), dtype=str, comment="#")
        if not ovr.empty:
            ovr["ratio"] = pd.to_numeric(ovr["ratio"], errors="coerce")
            ovr["ex_date"] = pd.to_datetime(ovr["ex_date"], format="%Y-%m-%d").dt.date
            self.store.upsert("corporate_actions", ovr.assign(source="override").rename(columns={"reason": "detail"})
                              [ACTION_COLUMNS].to_dict("records"))
        if marker:
            self.store.set_meta("backfill:corporate_actions", marker)
        return {"from": str(start), "rows": n, "overrides": len(ovr)}

    def _update_results(self, today: date, cal: TradingCalendar) -> dict:
        start, marker = self._api_backfill_start("results_calendar", today)
        nse = self.cfg["sources"]["nse"]
        kw = list(self.cfg["update"]["results_purpose_keywords"])
        lead = int(self.cfg["update"]["results_announce_lead_sessions"])
        n = 0
        for s, e in nse_misc.date_windows(start, today + timedelta(days=90), int(nse["api_window_days"])):
            content = self.http.fetch(nse_misc.api_range_url(nse["urls"]["board_meetings"], s, e), api=True)
            df = nse_misc.parse_board_meetings(content, kw)
            rows = []
            for r in df.itertuples(index=False):
                est = r.announced_at is None or pd.isna(r.announced_at)
                announced = r.announced_at if not est else datetime.combine(
                    cal.add_sessions(r.meeting_date, -lead), datetime.min.time()).isoformat()
                rows.append({"symbol": r.symbol, "meeting_date": r.meeting_date, "purpose": r.purpose,
                             "announced_at": announced, "announced_at_estimated": int(est), "source": "nse_api"})
            n += self.store.upsert("results_calendar", rows)
        if marker:
            self.store.set_meta("backfill:results_calendar", marker)
        return {"from": str(start), "rows": n}

    def _update_fno_ban(self, cal: TradingCalendar, latest: date, full: bool) -> dict:
        n_recent = int(self.cfg["update"]["bhavcopy_recent_sessions"])
        start = self.window_start if full else cal.add_sessions(latest, -(n_recent - 1))
        have = set(self.store.query("SELECT date FROM fno_ban_days")["date"])
        todo = [d for d in cal.sessions_between(start, latest) if d.isoformat() not in have]
        got, missing = 0, 0
        for d in todo:
            url, key = nse_misc.fno_ban_url(self.cfg, d)
            try:
                trade_date, syms = nse_misc.parse_fno_ban(self.http.fetch(url, cache_key=key))
            except NotFound:
                missing += 1
                continue
            self.store.upsert("fno_ban", [{"date": trade_date, "symbol": s} for s in syms])
            self.store.upsert("fno_ban_days", [{"date": d, "n_symbols": len(syms),
                                                "fetched_at": datetime.now(IST).isoformat(timespec="seconds")}])
            got += 1
        return {"requested": len(todo), "stored": got, "not_found": missing}

    def _update_fii_dii(self) -> dict:
        content = self.http.fetch(self.cfg["sources"]["nse"]["urls"]["fii_dii"], api=True)
        df = nse_misc.parse_fii_dii(content)
        self.store.upsert("fii_dii", df.to_dict("records"))
        return {"rows": len(df), "dates": sorted({str(d) for d in df["date"]})}
