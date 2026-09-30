"""Daily setup scan over the point-in-time universe.

For a scan date ``d``:

1. members = point-in-time base-index members on ``d`` (no survivorship bias);
2. each stock's frame is cut at ``d`` *before* anything is computed (no look-ahead);
3. indicators, trend filter and detectors run; RS rank = percentile of the RS score
   across that day's members;
4. signals on ``d`` that pass the trend filter get ATR and structure stops, a
   ``risk.target_r_multiple`` target, and event notes (days to next results as
   announced by ``d``, F&O ban on ``d``).

``symbol_history`` runs the same pipeline over a whole history (Phase 3/5 use it).
"""
from __future__ import annotations

import logging
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from swing.common.config import Config
from swing.data.calendar import TradingCalendar
from swing.data.universe import universe_on
from swing.features.indicators import compute_indicators
from swing.scanner.setups import detect_all
from swing.scanner.trend import RULES, trend_filter

log = logging.getLogger("swing.scanner")

CONTEXT_COLUMNS = ["open", "high", "low", "close", "raw_close", "volume", "atr", "rsi", "volume_ratio",
                   "avg_turnover_cr", "pct_from_high52", "rs_m3", "rs_m6", "rs_score", "ema20", "ema50",
                   "sma50", "sma150", "sma200", "range_ratio"]


def symbol_history(frame: pd.DataFrame, bench: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(indicators + trend columns, all detector signals joined with that day's context)."""
    ind = compute_indicators(frame, bench, cfg)
    tf = trend_filter(ind, cfg)
    ind = pd.concat([ind, tf], axis=1)
    sig = detect_all(ind, cfg)
    if sig.empty:
        return ind, sig
    ctx = ind[["date"] + CONTEXT_COLUMNS + RULES + ["trend_pass"]]
    return ind, sig.merge(ctx, on="date", how="left")


def stops_and_targets(sig: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Reference levels using the signal-day close as the entry reference (the backtest
    enters at the next open)."""
    r = cfg["risk"]
    out = sig.copy()
    out["entry_ref"] = out["close"]
    out["stop_atr"] = out["close"] - float(r["atr_stop_multiple"]) * out["atr"]
    out["stop_structure"] = out["structure_stop"] * (1 - float(r["structure_stop_buffer"]))
    out["stop"] = out["stop_atr"] if r["default_stop_method"] == "atr" else out["stop_structure"]
    risk = out["entry_ref"] - out["stop"]
    out["risk_pct"] = risk / out["entry_ref"]
    out["target"] = out["entry_ref"] + float(r["target_r_multiple"]) * risk
    out["reward_pct"] = (out["target"] - out["entry_ref"]) / out["entry_ref"]
    out["risk_ok"] = out["risk_pct"].between(float(r["min_stop_distance"]), float(r["max_stop_distance"]))
    return out


def _event_notes(store, symbols: list[str], d: date, cal: TradingCalendar) -> pd.DataFrame:
    """Days to the next results meeting known on ``d``, and F&O ban status on ``d``."""
    rc = store.query(
        "SELECT symbol, MIN(meeting_date) AS next_results FROM results_calendar "
        "WHERE meeting_date > ? AND announced_at <= ? GROUP BY symbol",
        (d.isoformat(), f"{d.isoformat()}T23:59:59"))
    ban = set(store.query("SELECT symbol FROM fno_ban WHERE date = ?", (d.isoformat(),))["symbol"])
    out = pd.DataFrame({"symbol": symbols})
    out = out.merge(rc, on="symbol", how="left")
    out["sessions_to_results"] = [
        (len(cal.sessions_between(d, date.fromisoformat(x))) - 1) if isinstance(x, str) else np.nan
        for x in out["next_results"]]
    out["fno_ban"] = out["symbol"].isin(ban)
    return out


def scan_date(store, cfg: Config, d: date, membership: pd.DataFrame, meta: pd.DataFrame,
              bench: pd.DataFrame, cal: TradingCalendar, symbols: Optional[list[str]] = None) -> dict:
    """Scan every point-in-time member on ``d``. Returns ``{"signals": frame, "summary": dict}``."""
    members = universe_on(membership, meta, d, cfg)
    if symbols is not None:
        members = members[members["symbol"].isin(symbols)]
    n_hist = int(cfg["indicators"]["history_sessions_for_scan"])
    bench = bench[pd.to_datetime(bench["date"]) <= pd.Timestamp(d)]
    latest_rows, sigs, no_bar = [], [], []
    for sym in members["symbol"]:
        f = store.read_stock(sym)
        if f is None or f.empty:
            no_bar.append(sym)
            continue
        f = f[pd.to_datetime(f["date"]) <= pd.Timestamp(d)].tail(n_hist)        # cut BEFORE computing
        if f.empty or pd.Timestamp(f["date"].iloc[-1]) != pd.Timestamp(d):
            no_bar.append(sym)
            continue
        ind, sig = symbol_history(f, bench, cfg)
        last = ind.iloc[-1]
        latest_rows.append({"symbol": sym, "rs_score": last["rs_score"], "trend_pass": bool(last["trend_pass"])})
        if not sig.empty:
            today = sig[pd.to_datetime(sig["date"]) == pd.Timestamp(d)]
            if not today.empty:
                sigs.append(today.assign(symbol=sym))
    lat = pd.DataFrame(latest_rows, columns=["symbol", "rs_score", "trend_pass"])
    lat["rs_rank"] = lat["rs_score"].rank(pct=True) * 100
    raw = pd.concat(sigs, ignore_index=True) if sigs else pd.DataFrame(columns=["symbol", "setup"])
    passed = raw[raw["trend_pass"].astype(bool)] if not raw.empty else raw
    if not passed.empty:
        passed = stops_and_targets(passed, cfg)
        passed = passed.merge(lat[["symbol", "rs_rank"]], on="symbol", how="left")
        passed = passed.merge(members[["symbol", "company_name", "cap_bucket", "sector"]], on="symbol", how="left")
        passed = passed.merge(_event_notes(store, list(passed["symbol"].unique()), d, cal), on="symbol", how="left")
        passed["notes"] = [_notes(r, cfg) for r in passed.itertuples(index=False)]
        passed = passed.sort_values(["rs_rank", "setup"], ascending=[False, True]).reset_index(drop=True)
    summary = {
        "date": str(d), "members": int(len(members)), "scanned": int(len(lat)),
        "no_bar_on_date": no_bar, "trend_pass": int(lat["trend_pass"].sum()),
        "raw_signals": int(len(raw)), "signals": int(len(passed)),
        "by_setup": {k: int(v) for k, v in passed["setup"].value_counts().items()} if not passed.empty else {},
    }
    return {"signals": passed, "summary": summary}


def _notes(r, cfg: Config) -> str:
    notes = []
    if not bool(r.risk_ok):
        notes.append(f"stop distance {r.risk_pct:.1%} outside {float(cfg['risk']['min_stop_distance']):.0%}-"
                     f"{float(cfg['risk']['max_stop_distance']):.0%}")
    if pd.notna(r.sessions_to_results):
        n = int(r.sessions_to_results)
        if n <= int(cfg["events"]["results_blackout_sessions"]):
            notes.append(f"results in {n} session(s) - blackout")
        else:
            notes.append(f"results in {n} sessions")
    if bool(r.fno_ban):
        notes.append("in F&O ban")
    return "; ".join(notes)
