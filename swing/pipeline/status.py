"""Status and alerts for your open positions as of the report date."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from swing.common.config import Config
from swing.data.calendar import TradingCalendar
from swing.data.universe import make_canonicalizer


def upcoming_events(store, symbols: list[str], d: date, cal: TradingCalendar, n: int) -> dict[str, list[str]]:
    """Results meetings announced by ``d`` and corporate-action ex-dates within ``n`` sessions."""
    horizon = cal.add_sessions(d, n)
    out: dict[str, list[str]] = {s: [] for s in symbols}
    rc = store.query("SELECT symbol, meeting_date FROM results_calendar WHERE meeting_date > ? AND meeting_date <= ? "
                     "AND announced_at <= ?", (d.isoformat(), horizon.isoformat(), f"{d.isoformat()}T23:59:59"))
    for r in rc.itertuples(index=False):
        if r.symbol in out:
            out[r.symbol].append(f"results on {r.meeting_date}")
    canon = make_canonicalizer(store.query("SELECT old_symbol, new_symbol, change_date FROM symbol_changes"))
    ca = store.query("SELECT symbol, ex_date, kind FROM corporate_actions WHERE ex_date > ? AND ex_date <= ?",
                     (d.isoformat(), horizon.isoformat()))
    for r in ca.itertuples(index=False):
        s = canon(r.symbol, d)
        if s in out:
            out[s].append(f"{r.kind} ex-date {r.ex_date}" + (" (not price-adjusted: consider exiting before)"
                                                             if r.kind in ("demerger", "arrangement", "rights") else ""))
    ban = set(store.query("SELECT symbol FROM fno_ban WHERE date = ?", (d.isoformat(),))["symbol"])
    for s in symbols:
        if s in ban:
            out[s].append("in F&O ban today")
    return out


def positions_status(store, cfg: Config, positions: pd.DataFrame, d: date, cal: TradingCalendar) -> list[dict]:
    if positions is None or positions.empty:
        return []
    n = int(cfg["pipeline"]["event_warning_sessions"])
    ev = upcoming_events(store, list(positions["symbol"]), d, cal, n)
    time_stop = int(cfg["risk"]["time_stop_sessions"])
    rows = []
    for p in positions.itertuples(index=False):
        f = store.read_stock(p.symbol)
        alerts = list(ev.get(p.symbol, []))
        if f is None or f.empty:
            rows.append({"symbol": p.symbol, "strategy": p.strategy, "alerts": ["no price data for this symbol"]})
            continue
        f = f[pd.to_datetime(f["date"]) <= pd.Timestamp(d)]
        last = f.iloc[-1]
        since = f[pd.to_datetime(f["date"]) >= pd.Timestamp(p.entry_date)]
        close = float(last["close"])
        if pd.Timestamp(last["date"]).date() < d:
            alerts.append(f"stale price: last bar {pd.Timestamp(last['date']).date()}")
        stop = None if pd.isna(p.stop) else float(p.stop)
        target = None if pd.isna(p.target) else float(p.target)
        if stop is not None and float(last["low"]) <= stop:
            alerts.append(f"STOP {stop:.2f} breached today (low {float(last['low']):.2f})")
        if target is not None and float(last["high"]) >= target:
            alerts.append(f"TARGET {target:.2f} reached today (high {float(last['high']):.2f})")
        held = len(since)
        if p.strategy == "swing" and held >= time_stop:
            alerts.append(f"time stop: held {held} sessions (limit {time_stop})")
        rows.append({
            "symbol": p.symbol, "strategy": p.strategy, "qty": int(p.qty), "entry_date": str(p.entry_date),
            "entry_price": float(p.entry_price), "last_close": close, "pnl_pct": close / float(p.entry_price) - 1,
            "pnl_value": (close - float(p.entry_price)) * int(p.qty), "stop": stop, "target": target,
            "to_stop_pct": None if stop is None else stop / close - 1,
            "to_target_pct": None if target is None else target / close - 1,
            "sessions_held": held, "alerts": alerts, "notes": p.notes,
        })
    return rows
