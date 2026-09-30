"""Data-quality checks. They flag; they never silently fix.

Severities: ``error`` (data is wrong), ``warn`` (suspicious), ``info``.

Checks:
* duplicate dates, impossible OHLC                                  -> error
* zero-volume days                                                  -> info
* missing sessions inside the stock's membership windows            -> warn above threshold
* adjusted-close move above the limit: on a known split/bonus date
  (a missed adjustment)                                             -> error, else warn
* stale data for current members                                    -> warn
* Yahoo vs bhavcopy close/volume on a random sample                 -> warn per mismatch
* Yahoo split ratio vs NSE announcements, bhavcopy-inferred vs NSE  -> warn per mismatch
"""
from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from swing import DISCLAIMER
from swing.common.config import Config
from swing.data.calendar import TradingCalendar
from swing.data.corporate_actions import gap_candidates

log = logging.getLogger("swing.data.quality")

ISSUE_COLUMNS = ["symbol", "date", "check_name", "severity", "detail"]


@dataclass
class QualityResult:
    run_id: str
    issues: pd.DataFrame
    summary: dict = field(default_factory=dict)
    report_path: Optional[Path] = None


def _issue(symbol, d, check, severity, detail) -> dict:
    return {"symbol": symbol, "date": None if d is None else str(pd.Timestamp(d).date()),
            "check_name": check, "severity": severity, "detail": detail}


# ---------------------------------------------------------------- per-frame checks
def check_frame(
    symbol: str,
    frame: pd.DataFrame,
    cfg: Config,
    known_action_dates: Optional[set] = None,
    demerger_dates: Optional[set] = None,
) -> list[dict]:
    """Structural checks on one stored stock frame.

    A large move on a known demerger ex-date is expected (prices are not adjusted for
    demergers) and is reported as info; the backtest skips trades spanning it.
    """
    q = cfg["quality"]
    out: list[dict] = []
    if frame is None or frame.empty:
        return [_issue(symbol, None, "empty_series", "error", "no rows stored")]
    dates = pd.to_datetime(frame["date"])
    for d in dates[dates.duplicated()].unique():
        out.append(_issue(symbol, d, "duplicate_date", "error", "date appears more than once"))

    o, h, l, c = (frame[k].astype(float) for k in ("open", "high", "low", "close"))
    bad = (
        o.isna() | h.isna() | l.isna() | c.isna()
        | (l <= 0) | (h < l) | (h + 1e-9 < np.maximum(o, c)) | (l - 1e-9 > np.minimum(o, c))
    )
    for i in np.flatnonzero(bad.to_numpy()):
        out.append(_issue(symbol, dates.iloc[i], "impossible_ohlc", "error",
                          f"O={o.iloc[i]} H={h.iloc[i]} L={l.iloc[i]} C={c.iloc[i]}"))

    zero = frame["volume"].fillna(0).astype(float) <= 0
    if zero.any():
        zd = dates[zero.to_numpy()]
        out.append(_issue(symbol, zd.iloc[-1], "zero_volume", "info",
                          f"{int(zero.sum())} zero-volume day(s), latest {zd.iloc[-1].date()}"))

    ordered = frame.assign(_d=dates).sort_values("_d").drop_duplicates("_d")
    move = ordered["close"].astype(float).pct_change().abs()
    known = set(pd.to_datetime(list(known_action_dates or [])))
    if "split_ratio" in ordered:
        known |= set(ordered.loc[ordered["split_ratio"].astype(float) != 1.0, "_d"])
    demergers = set(pd.to_datetime(list(demerger_dates or [])))
    for i in np.flatnonzero((move > float(q["max_daily_move"])).to_numpy()):
        d = ordered["_d"].iloc[i]
        if d in demergers and d not in known:
            out.append(_issue(symbol, d, "demerger_move", "info",
                              f"adjusted close moved {move.iloc[i]:.1%} on a demerger ex-date (not price-adjusted)"))
        elif d in known:
            out.append(_issue(symbol, d, "jump_on_action_date", "error",
                              f"adjusted close moved {move.iloc[i]:.1%} on a split/bonus ex-date (missed adjustment?)"))
        else:
            out.append(_issue(symbol, d, "large_move", "warn",
                              f"adjusted close moved {move.iloc[i]:.1%} with no known corporate action"))
    return out


def check_missing_sessions(
    symbol: str, frame: pd.DataFrame, intervals: pd.DataFrame, calendar: TradingCalendar,
    window_start: date, latest: date, cfg: Config,
) -> list[dict]:
    """Sessions missing inside the stock's own membership windows."""
    if frame is None or frame.empty or intervals.empty:
        return []
    have = set(pd.to_datetime(frame["date"]).dt.date)
    first_have = min(have)
    expected: set[date] = set()
    for r in intervals.itertuples(index=False):
        s = pd.Timestamp(r.start_date).date()
        if int(r.start_before_window):
            s = max(s, first_have)  # listing date unknown: start from first stored bar
        s = max(s, window_start)
        open_ended = r.end_date is None or pd.isna(r.end_date)
        end_excl = None if open_ended else pd.Timestamp(r.end_date).date()
        e = latest if open_ended else min(latest, end_excl)
        if s <= e:
            expected |= {d for d in calendar.sessions_between(s, e) if open_ended or d < end_excl}
    if not expected:
        return []
    missing = sorted(expected - have)
    frac = len(missing) / len(expected)
    if not missing:
        return []
    sev = "warn" if frac > float(cfg["quality"]["missing_sessions_warn_frac"]) else "info"
    return [_issue(symbol, missing[-1], "missing_sessions", sev,
                   f"{len(missing)}/{len(expected)} sessions missing ({frac:.1%}); e.g. {[str(x) for x in missing[:5]]}")]


def check_stale(symbol: str, frame: pd.DataFrame, calendar: TradingCalendar, latest: date, cfg: Config) -> list[dict]:
    if frame is None or frame.empty:
        return [_issue(symbol, None, "stale", "warn", "current member with no stored data")]
    last = pd.Timestamp(frame["date"].max()).date()
    lag = len(calendar.sessions_between(last, latest)) - 1
    if lag > int(cfg["quality"]["stale_after_sessions"]):
        return [_issue(symbol, last, "stale", "warn", f"last bar {last}, {lag} sessions behind {latest}")]
    return []


def crosscheck_bhavcopy(symbol: str, frame: pd.DataFrame, bhav: pd.DataFrame, cfg: Config) -> list[dict]:
    """Compare stored raw close/volume with bhavcopy on overlapping dates."""
    q = cfg["quality"]
    if frame is None or frame.empty or bhav.empty:
        return []
    b = bhav[bhav["symbol"] == symbol]
    b = b[b["series"] == "EQ"] if (b["series"] == "EQ").any() else b
    m = frame.assign(date=pd.to_datetime(frame["date"])).merge(
        b[["date", "close", "volume"]].rename(columns={"close": "b_close", "volume": "b_volume"}), on="date")
    out = []
    for r in m.itertuples(index=False):
        dc = abs(r.raw_close - r.b_close) / r.b_close if r.b_close else np.nan
        if dc > float(q["crosscheck_close_tolerance"]):
            out.append(_issue(symbol, r.date, "crosscheck_close", "warn",
                              f"yahoo raw close {r.raw_close:.2f} vs bhavcopy {r.b_close:.2f} ({dc:.2%})"))
        if r.b_volume and r.b_volume > 0:
            dv = abs(r.raw_volume - r.b_volume) / r.b_volume
            if dv > float(q["crosscheck_volume_tolerance"]):
                out.append(_issue(symbol, r.date, "crosscheck_volume", "warn",
                                  f"yahoo raw volume {r.raw_volume:.0f} vs bhavcopy {r.b_volume:.0f} ({dv:.1%})"))
    return out


def crosscheck_actions(
    frames: dict[str, pd.DataFrame], announced: pd.DataFrame, bhav: pd.DataFrame, cfg: Config,
) -> list[dict]:
    """Split/bonus consistency for stored symbols.

    * Yahoo symbols: each NSE announcement must appear in Yahoo's split column.
    * Bhavcopy-built symbols: each overnight gap that looks like a split must have
      an announcement (else "possible unrecorded action"), and vice versa.
    """
    tol = float(cfg["quality"]["crosscheck_ratio_tolerance"])
    out: list[dict] = []
    ann = pd.DataFrame(columns=["symbol", "ex_date", "ratio"])
    if announced is not None and not announced.empty:
        ann = announced.groupby(["symbol", "ex_date"], as_index=False)["ratio"].prod()
        ann["ex_date"] = pd.to_datetime(ann["ex_date"])
    for sym, f in frames.items():
        if f is None or f.empty:
            continue
        dates = pd.to_datetime(f["date"])
        a = ann[(ann["symbol"] == sym) & (ann["ex_date"] > dates.min()) & (ann["ex_date"] <= dates.max())]
        if (f["source"] == "yfinance").all():
            for r in a.itertuples(index=False):
                row = f[dates == r.ex_date]
                yr = float(row["split_ratio"].iloc[0]) if not row.empty else np.nan
                if not np.isfinite(yr) or abs(yr - r.ratio) / r.ratio > tol:
                    out.append(_issue(sym, r.ex_date, "action_mismatch_source", "warn",
                                      f"NSE announced ratio {r.ratio:g}, stored split_ratio "
                                      f"{yr if np.isfinite(yr) else 'no bar'}"))
            continue
        rows = f[["date", "raw_open", "raw_close"]].rename(columns={"raw_open": "open", "raw_close": "close"})
        gaps = gap_candidates(rows.assign(symbol=sym), cfg)
        gap_dates = set(pd.to_datetime(gaps["ex_date"]))
        for r in gaps.itertuples(index=False):
            if pd.Timestamp(r.ex_date) not in set(a["ex_date"]):
                out.append(_issue(sym, r.ex_date, "possible_unrecorded_action", "warn",
                                  f"overnight gap looks like a {r.ratio:g}x split/bonus but NSE announced none ({r.detail})"))
        for r in a.itertuples(index=False):
            if r.ex_date not in gap_dates:
                out.append(_issue(sym, r.ex_date, "action_without_gap", "info",
                                  f"NSE announced ratio {r.ratio:g}; no matching overnight gap in bhavcopy"))
    return out


def crosscheck_indices(store, cfg: Config, start: date, end: date) -> list[dict]:
    """Yahoo-primary index closes vs NSE's own all-indices file on overlapping days."""
    tol = float(cfg["quality"]["index_crosscheck_tolerance"])
    specs = cfg["sources"]["indices"]
    out: list[dict] = []
    for name in [n for n in specs if specs[n]["primary"] == "yahoo"]:
        y = store.read_index(name)
        n = store.read_nse_index_daily([specs[name]["nse_name"]], start, end)
        if y is None or y.empty or n.empty:
            continue
        m = y.assign(date=pd.to_datetime(y["date"])).merge(n[["date", "close"]], on="date", suffixes=("", "_nse"))
        diff = (m["close"] - m["close_nse"]).abs() / m["close_nse"]
        bad = m[diff > tol]
        if not bad.empty:
            out.append(_issue(name, bad["date"].iloc[-1], "index_crosscheck", "warn",
                              f"{len(bad)}/{len(m)} days differ from NSE by > {tol:.1%}; worst {diff.max():.2%}"))
    return out


# ---------------------------------------------------------------- report
def summarize(issues: pd.DataFrame) -> dict:
    if issues.empty:
        return {"n_issues": 0, "by_severity": {}, "by_check": {}, "symbols_with_errors": 0}
    return {
        "n_issues": int(len(issues)),
        "by_severity": {k: int(v) for k, v in issues["severity"].value_counts().items()},
        "by_check": {f"{c}/{s}": int(n)
                     for (c, s), n in issues.groupby(["check_name", "severity"]).size().items()},
        "symbols_with_errors": int(issues.loc[issues["severity"] == "error", "symbol"].nunique()),
    }


def write_markdown(result: QualityResult, extra: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    s = result.summary
    lines = [
        f"# Data quality report — run {result.run_id}",
        "",
        f"_{DISCLAIMER}_",
        "",
        f"Generated {datetime.now().isoformat(timespec='seconds')}",
        "",
    ]
    if extra.get("survivorship_warning"):
        lines += [f"> **{extra['survivorship_warning']}**", ""]
    lines += ["## Summary", "", f"- Issues: {s.get('n_issues', 0)}",
              f"- By severity: {json.dumps(s.get('by_severity', {}))}",
              f"- Symbols with errors: {s.get('symbols_with_errors', 0)}"]
    for k, v in extra.items():
        if k != "survivorship_warning":
            lines.append(f"- {k}: {v}")
    lines += ["", "## By check", "", "| check / severity | count |", "|---|---:|"]
    for k, v in sorted(s.get("by_check", {}).items()):
        lines.append(f"| {k} | {v} |")
    iss = result.issues
    for sev in ("error", "warn"):
        sub = iss[iss["severity"] == sev].head(200)
        lines += ["", f"## {sev.title()}s (first 200)", "", "| symbol | date | check | detail |", "|---|---|---|---|"]
        for r in sub.itertuples(index=False):
            lines.append(f"| {r.symbol} | {r.date or ''} | {r.check_name} | {str(r.detail).replace('|', '/')} |")
    path = out_dir / f"quality_{result.run_id}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "quality_latest.md").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    return path


def run_quality(
    cfg: Config, store, calendar: TradingCalendar, membership: pd.DataFrame, run_id: str,
    latest: date, current_members: set[str], extra: Optional[dict] = None,
) -> QualityResult:
    """Run every check over the stored data and persist issues + a markdown report."""
    q = cfg["quality"]
    window_start = pd.Timestamp(cfg["history"]["start_date"]).date()
    base = membership[membership["index_name"] == cfg["universe"]["base_index"]]
    from swing.data.universe import make_canonicalizer

    canon = make_canonicalizer(store.query("SELECT old_symbol, new_symbol, change_date FROM symbol_changes"))

    def canonical(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        df = df.copy()
        df["symbol"] = [canon(s, pd.Timestamp(d).date() - pd.Timedelta(days=1).to_pytimedelta())
                        for s, d in zip(df["symbol"], df["ex_date"])]
        return df

    announced = canonical(store.query("SELECT symbol, ex_date, ratio FROM corporate_actions "
                                      "WHERE source='nse_announcement' AND kind IN ('split', 'bonus')"))
    action_dates: dict[str, set] = {}
    for r in announced.itertuples(index=False):
        action_dates.setdefault(r.symbol, set()).add(r.ex_date)
    dem = canonical(store.query("SELECT symbol, ex_date FROM corporate_actions WHERE kind = 'demerger'"))
    demerger_dates: dict[str, set] = {}
    for r in dem.itertuples(index=False):
        demerger_dates.setdefault(r.symbol, set()).add(r.ex_date)

    issues: list[dict] = []
    frames: dict[str, pd.DataFrame] = {}
    for sym in store.stock_symbols():
        f = store.read_stock(sym)
        frames[sym] = f
        issues += check_frame(sym, f, cfg, action_dates.get(sym), demerger_dates.get(sym))
        issues += check_missing_sessions(sym, f, base[base["symbol"] == sym], calendar, window_start, latest, cfg)
    for sym in sorted(current_members):
        issues += check_stale(sym, frames.get(sym), calendar, latest, cfg)

    # Yahoo vs bhavcopy on a seeded random sample of current members
    n_sessions = int(q["crosscheck_sessions"])
    start = calendar.add_sessions(latest, -(n_sessions - 1))
    yahoo_syms = [s for s in sorted(current_members) if frames.get(s) is not None
                  and not frames[s].empty and (frames[s]["source"] == "yfinance").any()]
    rng = random.Random(int(cfg["meta"]["random_seed"]) + latest.toordinal())
    sample = rng.sample(yahoo_syms, min(int(q["crosscheck_sample_size"]), len(yahoo_syms)))
    bhav = store.read_bhavcopy(sample, start, latest)
    compared = 0
    for sym in sample:
        f = frames[sym]
        f = f[pd.to_datetime(f["date"]) >= pd.Timestamp(start)]
        issues += crosscheck_bhavcopy(sym, f, bhav, cfg)
        compared += int(not bhav[bhav["symbol"] == sym].empty) if not bhav.empty else 0

    issues += crosscheck_actions(frames, announced, pd.DataFrame(), cfg)
    issues += crosscheck_indices(store, cfg, start, latest)

    df = pd.DataFrame(issues, columns=ISSUE_COLUMNS)
    result = QualityResult(run_id=run_id, issues=df, summary=summarize(df))
    info = dict(extra or {})
    info.update({"stocks_checked": len(frames), "crosscheck_sample": len(sample),
                 "crosscheck_with_bhavcopy": compared, "latest_session": str(latest)})
    result.summary.update({k: v for k, v in info.items()})
    with store.connect() as conn:
        conn.execute("DELETE FROM data_quality_issues WHERE run_id = ?", (run_id,))
        conn.executemany(
            "INSERT INTO data_quality_issues (run_id, symbol, date, check_name, severity, detail) VALUES (?,?,?,?,?,?)",
            [(run_id, r["symbol"], r["date"], r["check_name"], r["severity"], r["detail"]) for r in issues],
        )
    result.report_path = write_markdown(result, info, cfg.path("paths.reports_dir"))
    result.summary["report_path"] = str(result.report_path)
    return result
