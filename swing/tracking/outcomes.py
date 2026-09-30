"""Record actual outcomes of logged predictions once they are known.

Same rule as the backtest labels: entry at the next session's open; label 1 if the target is
reached before the stop within ``horizon`` sessions (stop first on the same bar). The outcome
R uses the logged stop: (exit - entry) / (entry - stop). A prediction whose window is not
complete and has not hit a barrier stays open.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from swing.backtest.signal_study import simulate_signal
from swing.common.config import Config
from swing.data.calendar import TradingCalendar
from swing.tracking.predictions import read_predictions


def resolve_outcomes(store, cfg: Config, latest: date) -> dict:
    open_ = read_predictions(store, "open")
    closed, still_open, no_data = 0, 0, 0
    stop_first = cfg["risk"]["same_bar_stop_and_target"] == "stop"
    updates = []
    for p in open_.itertuples(index=False):
        f = store.read_stock(p.symbol)
        if f is None or f.empty or p.stop is None or p.target is None or not np.isfinite(p.stop):
            no_data += 1
            continue
        f = f[pd.to_datetime(f["date"]) <= pd.Timestamp(latest)].reset_index(drop=True)
        k = int(pd.to_datetime(f["date"]).searchsorted(pd.Timestamp(p.signal_date), side="right"))
        if k >= len(f):
            still_open += 1
            continue
        o, h, l, c = (f[x].to_numpy(float) for x in ("open", "high", "low", "close"))
        entry = o[k]
        if entry <= p.stop:
            r = {"label": 0, "exit_price": entry, "exit_reason": "gap_below_stop_at_entry", "sessions": 1}
        else:
            r = simulate_signal(o, h, l, c, k, entry, float(p.stop), float(p.target), int(p.horizon_sessions), stop_first)
            complete = (k + int(p.horizon_sessions) - 1) < len(f)
            if r["exit_reason"] == "time_stop" and not complete:
                still_open += 1
                continue
        exit_idx = min(k + r["sessions"] - 1, len(f) - 1)
        risk = entry - float(p.stop)
        updates.append((int(r["label"]), float((r["exit_price"] - entry) / risk) if risk > 0 else None,
                        str(pd.Timestamp(f["date"].iloc[exit_idx]).date()), r["exit_reason"], int(p.id)))
        closed += 1
    with store.connect() as conn:
        conn.executemany("UPDATE predictions SET status='closed', outcome_label=?, outcome_r=?, outcome_date=?, "
                         "extra_json=json_set(COALESCE(extra_json,'{}'), '$.exit_reason', ?) WHERE id=?", updates)
    return {"closed_now": closed, "still_open": still_open, "no_data": no_data}
