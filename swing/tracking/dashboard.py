"""Tracking dashboard: live outcomes vs expectations, rolling expectancy, drawdown, drift alerts.

Expected hit rate per closed prediction = the model's probability when one was logged, otherwise
the setup's historical target-hit rate from the latest backtest's signal study.
Drift alerts (``tracking.drift``):
* performance: with >= ``min_closed_trades`` closed, the actual hit rate is more than
  ``max_win_rate_shortfall`` below the expected one;
* features: population stability index (PSI) of recent signals' features vs the training
  period above ``psi_threshold``.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from swing import DISCLAIMER
from swing.common.config import Config
from swing.tracking.predictions import read_predictions


def psi(reference: np.ndarray, recent: np.ndarray, bins: int) -> float:
    ref, rec = reference[np.isfinite(reference)], recent[np.isfinite(recent)]
    if len(ref) < 50 or len(rec) < 20:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return float("nan")
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, edges)[0] / len(ref)
    b = np.histogram(rec, edges)[0] / len(rec)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def _setup_expectations(store) -> dict:
    from swing.pipeline.daily import _setup_stats

    return _setup_stats(store)


def feature_drift(store, cfg: Config, latest: date) -> dict:
    from swing.backtest.data import build_backtest_data
    from swing.models.features import build_features, feature_inputs

    dr = cfg["tracking"]["drift"]
    data = build_backtest_data(store, cfg)
    sig = data.signals
    sess = pd.DatetimeIndex(pd.to_datetime(data.sessions))
    cut = sess[max(sess.searchsorted(pd.Timestamp(latest)) - int(dr["recent_sessions"]), 0)]
    X = build_features(sig, feature_inputs(data, store, cfg), cfg)
    d = pd.to_datetime(sig["date"]).reset_index(drop=True)
    ref_end = pd.Timestamp(cfg["ml"]["walk_forward"]["holdout_start"])
    ref, rec = X[d < min(ref_end, cut)], X[d >= cut]
    out = {"recent_from": str(cut.date()), "recent_signals": int(len(rec)), "reference_signals": int(len(ref)),
           "psi": {}}
    for f in dr["psi_features"]:
        if f in X.columns:
            out["psi"][f] = psi(ref[f].to_numpy(float), rec[f].to_numpy(float), int(dr["psi_bins"]))
    thr = float(dr["psi_threshold"])
    out["shifted"] = sorted([k for k, v in out["psi"].items() if np.isfinite(v) and v > thr])
    return out


def dashboard(store, cfg: Config, latest: date, include_features: bool = True, paper: dict | None = None) -> dict:
    tr, dr = cfg["tracking"], cfg["tracking"]["drift"]
    p = read_predictions(store)
    exp = _setup_expectations(store)
    closed = p[p["status"] == "closed"].copy()
    out = {"disclaimer": DISCLAIMER, "as_of": str(latest), "predictions": {
        "total": int(len(p)), "open": int((p["status"] == "open").sum()), "closed": int(len(closed)),
        "by_source": {k: int(v) for k, v in p["source"].value_counts().items()}}}
    alerts = []
    if len(closed):
        closed["expected"] = [pw if pd.notna(pw) else exp.get(s, {}).get("hit_rate", np.nan)
                              for pw, s in zip(closed["p_win"], closed["setup"])]
        closed = closed.sort_values(["outcome_date", "id"])
        cum = closed["outcome_r"].fillna(0).cumsum()
        roll = int(tr["dashboard_rolling_trades"])
        out["live"] = {
            "hit_rate": float(closed["outcome_label"].mean()), "expected_hit_rate": float(closed["expected"].mean()),
            "mean_r": float(closed["outcome_r"].mean()), "rolling_hit_rate": float(closed["outcome_label"].tail(roll).mean()),
            "rolling_expectancy_r": float(closed["outcome_r"].tail(roll).mean()),
            "cumulative_r": float(cum.iloc[-1]), "max_drawdown_r": float((cum - cum.cummax()).min()),
            "by_setup": {s: {"n": int(len(g)), "hit_rate": float(g["outcome_label"].mean()),
                             "mean_r": float(g["outcome_r"].mean()),
                             "backtest_hit_rate": exp.get(s, {}).get("hit_rate"),
                             "backtest_mean_r_net": exp.get(s, {}).get("mean_r_net")}
                         for s, g in closed.groupby("setup")},
            "curve": [{"date": d, "cum_r": float(v)} for d, v in zip(closed["outcome_date"], cum)],
        }
        if len(closed) >= int(dr["min_closed_trades"]):
            short = out["live"]["expected_hit_rate"] - out["live"]["hit_rate"]
            if short > float(dr["max_win_rate_shortfall"]):
                alerts.append(f"performance drift: hit rate {out['live']['hit_rate']:.0%} is {short:.0%} below the "
                              f"expected {out['live']['expected_hit_rate']:.0%} over {len(closed)} closed trades")
        else:
            out["live"]["note"] = f"{len(closed)} closed; drift is assessed from {int(dr['min_closed_trades'])}"
    if include_features:
        fd = feature_drift(store, cfg, latest)
        out["feature_drift"] = fd
        if fd["shifted"]:
            alerts.append(f"feature drift (PSI > {float(dr['psi_threshold'])}): {fd['shifted']}")
    out["expectations"] = {"swing_setups": exp}
    from swing.momentum.runner import latest_momentum

    lm = latest_momentum(store)
    if lm:
        out["expectations"]["momentum_backtest"] = {"cagr_post_tax": lm["post_tax"]["cagr"],
                                                    "max_drawdown": lm["post_tax"]["max_drawdown"]}
    if paper:
        out["paper"] = {k: {x: v.get(x) for x in ("days", "total_return", "max_drawdown", "trades")}
                        for k, v in paper.get("books", {}).items()}
    out["alerts"] = alerts
    return out
