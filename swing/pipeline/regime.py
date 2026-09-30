"""Market regime summary for the daily report (values as of the report date)."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from swing.common.config import Config


def regime_summary(store, cfg: Config, d: date, breadth: float | None = None) -> dict:
    rg = cfg["regime"]
    n = store.read_index(rg["index"])
    n = n.assign(date=pd.to_datetime(n["date"])).set_index("date")["close"].sort_index()
    n = n[n.index <= pd.Timestamp(d)]
    long_n, half_n = int(rg["no_new_longs_below_sma"]), int(rg["reduced_size_below_sma"])
    close = float(n.iloc[-1])
    s_long = float(n.rolling(long_n).mean().iloc[-1])
    s_half = float(n.rolling(half_n).mean().iloc[-1])
    out = {"date": str(n.index[-1].date()), "nifty_close": close,
           f"nifty_sma{long_n}": s_long, f"nifty_sma{half_n}": s_half,
           "nifty_vs_sma200_pct": close / s_long - 1, "nifty_ret_20d": close / float(n.iloc[-21]) - 1,
           "above_sma200": close >= s_long, "above_sma50": close >= s_half}
    vix = store.read_index("india_vix")
    if vix is not None and not vix.empty:
        v = vix.assign(date=pd.to_datetime(vix["date"])).set_index("date")["close"].sort_index()
        out["india_vix"] = float(v[v.index <= pd.Timestamp(d)].iloc[-1])
    if breadth is not None:
        out["breadth_above_sma200"] = breadth
    live = cfg["momentum"]["live"]
    if close < s_long:
        out["swing_rule"] = "no new swing longs (Nifty below its 200-day average)"
        out["momentum_rule"] = ("momentum portfolio half-invested (hold " + str(int(cfg["momentum"]["hold_top_n"]) // 2)
                                + " names)") if live["regime_mode"] == "half" else (
            "momentum portfolio in cash" if live["regime_mode"] == "cash" else "momentum fully invested")
    else:
        out["swing_rule"] = "new swing longs allowed" + (" at half size (Nifty below its 50-day average)"
                                                         if close < s_half else "")
        out["momentum_rule"] = f"momentum fully invested ({int(cfg['momentum']['hold_top_n'])} names)"
    return out
