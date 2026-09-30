"""Signal-level study: every signal traded on its own (no portfolio constraints).

Each signal enters at the next session's open (with slippage) and exits at the stop,
the ``target_r`` target or the time stop, with the same-bar rule (stop first). The result
per signal is the triple-barrier outcome Phase 5 uses as its label, plus the maximum
favourable/adverse excursion in ATR units and the net return after round-trip costs.

This measures whether each setup has an edge at all, independent of the portfolio's
slot allocation (which, with slots usually full, mostly trades the highest-priority setup).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from swing.backtest.costs import CostModel
from swing.backtest.data import BacktestData
from swing.common.config import Config


STUDY_COLUMNS = ["date", "symbol", "setup", "entry_date", "label", "exit_reason", "sessions", "ret_net", "r_net",
                 "mfe_atr", "mae_atr", "risk_pct", "rs_rank", "sector"]


def simulate_signal(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, entry_idx: int,
                    entry: float, stop: float, target: float, horizon: int, stop_first: bool = True) -> dict:
    """Walk bars from ``entry_idx`` (the entry day, entered at its open) for up to ``horizon`` sessions.

    Returns ``label`` (1 = target before stop), ``exit_price``, ``exit_reason``, ``sessions``,
    ``mfe`` and ``mae`` (max favourable / adverse move from entry, in price units).
    """
    mfe = mae = 0.0
    n = len(o)
    last = min(entry_idx + horizon, n) - 1
    for j in range(entry_idx, last + 1):
        if j > entry_idx and o[j] <= stop:
            return {"label": 0, "exit_price": o[j], "exit_reason": "gap_stop", "sessions": j - entry_idx + 1,
                    "mfe": max(mfe, h[j] - entry), "mae": min(mae, o[j] - entry)}
        if j > entry_idx and o[j] >= target:
            return {"label": 1, "exit_price": o[j], "exit_reason": "gap_target", "sessions": j - entry_idx + 1,
                    "mfe": max(mfe, h[j] - entry), "mae": min(mae, l[j] - entry)}
        hit_s, hit_t = l[j] <= stop, h[j] >= target
        mfe, mae = max(mfe, h[j] - entry), min(mae, l[j] - entry)
        if hit_s and (not hit_t or stop_first):
            return {"label": 0, "exit_price": stop, "exit_reason": "stop", "sessions": j - entry_idx + 1,
                    "mfe": mfe, "mae": mae}
        if hit_t:
            return {"label": 1, "exit_price": target, "exit_reason": "target", "sessions": j - entry_idx + 1,
                    "mfe": mfe, "mae": mae}
    return {"label": 0, "exit_price": c[last], "exit_reason": "time_stop", "sessions": last - entry_idx + 1,
            "mfe": mfe, "mae": mae}


def study(data: BacktestData, cfg: Config, stop_method: str = "atr", target_r: float | None = None) -> pd.DataFrame:
    """One row per signal with its independent outcome (signals without a next bar are dropped)."""
    rk = cfg["risk"]
    target_r = float(rk["target_r_multiple"]) if target_r is None else target_r
    horizon = int(rk["time_stop_sessions"])
    stop_first = rk["same_bar_stop_and_target"] == "stop"
    costs = CostModel.from_config(cfg)
    rows = []
    for sym, g in data.signals.groupby("symbol"):
        b = data.bars.get(sym)
        if b is None:
            continue
        idx = b.index
        o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        turnover = b["avg_turnover_cr"].to_numpy(float)
        for s in g.itertuples(index=False):
            k = idx.searchsorted(pd.Timestamp(s.date), side="right")        # next session's bar
            if k >= len(idx):
                continue
            slip = costs.slippage_per_side(turnover[k - 1])
            entry = o[k] * (1 + slip)
            stop = entry - float(rk["atr_stop_multiple"]) * s.atr if stop_method == "atr" else \
                s.structure_stop * (1 - float(rk["structure_stop_buffer"]))
            risk = entry - stop
            if not (float(rk["min_stop_distance"]) <= risk / entry <= float(rk["max_stop_distance"])) or o[k] <= stop:
                continue
            r = simulate_signal(o, h, l, c, k, entry, stop, entry + target_r * risk, horizon, stop_first)
            exit_px = r["exit_price"] * (1 - slip)
            value = entry * 100
            cost_pct = (costs.buy_charges(value) + costs.sell_charges(exit_px * 100)) / value
            ret = exit_px / entry - 1 - cost_pct
            rows.append({"date": s.date, "symbol": sym, "setup": s.setup, "entry_date": idx[k], "label": r["label"],
                         "exit_reason": r["exit_reason"], "sessions": r["sessions"], "ret_net": ret,
                         "r_net": ret * entry / risk, "mfe_atr": r["mfe"] / s.atr, "mae_atr": -r["mae"] / s.atr,
                         "risk_pct": risk / entry, "rs_rank": s.rs_rank, "sector": s.sector})
    return pd.DataFrame(rows, columns=STUDY_COLUMNS)


def summarize(st: pd.DataFrame) -> dict:
    """Per setup and per (setup, year): count, target-hit rate, mean net R and %, and a 95% CI on R."""
    def agg(g: pd.DataFrame) -> dict:
        n = len(g)
        m, sd = g["r_net"].mean(), g["r_net"].std()
        return {"signals": int(n), "hit_rate": float(g["label"].mean()), "mean_r_net": float(m),
                "mean_ret_net": float(g["ret_net"].mean()), "ci95_r": [float(m - 1.96 * sd / np.sqrt(n)),
                                                                     float(m + 1.96 * sd / np.sqrt(n))] if n > 1 else None,
                "median_sessions": float(g["sessions"].median())}
    if st.empty:
        return {"all": None, "by_setup": {}, "by_setup_year": {}}
    out = {"all": agg(st), "by_setup": {k: agg(g) for k, g in st.groupby("setup")}}
    yr = st.assign(year=pd.to_datetime(st["date"]).dt.year)
    out["by_setup_year"] = {f"{s}|{y}": agg(g) for (s, y), g in yr.groupby(["setup", "year"])}
    return out
