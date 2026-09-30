"""Scheduled retraining with champion vs challenger (``tracking.retrain``).

* Due weekly (first daily run of each ISO week) or monthly, and early when a drift alert fires
  (``on_drift``; at most every ``drift_min_days_between`` days while the alert stands).
* The challenger is trained only on labelled signals ending a purge gap before the evaluation
  window (the last ``champion_eval_months``), so neither model saw that window.
* Incumbent: the champion if it was also trained before the window; with no champion, a
  constant base-rate predictor (so a model must add information to be deployed at all).
* The challenger replaces the incumbent only if its log loss on the window is lower by more
  than ``min_improvement``. Every run is recorded; promote and rollback are manual too.
"""
from __future__ import annotations

import json
from datetime import date, datetime
from typing import Optional

import numpy as np
import pandas as pd

from swing.common.config import Config
from swing.common.timeutil import IST


def retrain_due(store, cfg: Config, today: date, drift_alert: bool) -> Optional[str]:
    rt = cfg["tracking"]["retrain"]
    if not rt["enabled"]:
        return None
    last = store.get_meta("last_retrain")
    d = None if last is None else date.fromisoformat(last[:10])
    if drift_alert and rt["on_drift"] and (d is None or (today - d).days >= int(rt["drift_min_days_between"])):
        return "drift alert"
    if d is None:
        return "never retrained"
    if rt["schedule"] == "weekly" and d.isocalendar()[:2] != today.isocalendar()[:2]:
        return "weekly schedule"
    if rt["schedule"] == "monthly" and (d.year, d.month) != (today.year, today.month):
        return "monthly schedule"
    return None


def _logloss(y, p) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def retrain(store, cfg: Config, reason: str) -> dict:
    from sklearn.metrics import roc_auc_score

    from swing.backtest.data import build_backtest_data
    from swing.backtest.signal_study import study
    from swing.models.features import build_features, feature_inputs
    from swing.models.registry import load_model, save_model, set_status
    from swing.models.walkforward import fit_model, fit_quantiles, make_dataset

    rt = cfg["tracking"]["retrain"]
    data = build_backtest_data(store, cfg)
    X = build_features(data.signals, feature_inputs(data, store, cfg), cfg)
    st = study(data, cfg, stop_method=cfg["ml"]["label"]["stop_method"], target_r=float(cfg["ml"]["label"]["target_r"]))
    ds = make_dataset(st, X, data.signals, data.sessions, cfg)
    last = ds["date"].max()
    eval_start = last - pd.DateOffset(months=int(rt["champion_eval_months"]))
    gap = int(cfg["ml"]["label"]["horizon_sessions"]) + int(cfg["ml"]["validation"]["embargo_sessions"])
    sess = pd.DatetimeIndex(pd.to_datetime(data.sessions))
    train_end = sess[max(sess.searchsorted(eval_start) - gap, 0)]
    train = ds[(ds["date"] >= pd.Timestamp(cfg["ml"]["walk_forward"]["first_train_start"])) & (ds["date"] <= train_end)]
    window = ds[ds["date"] >= eval_start]
    seed = int(cfg["meta"]["random_seed"])
    challenger = fit_model("lgbm", train, data.sessions, cfg, seed)
    y = window["label"].to_numpy()
    pc = challenger.predict(window)
    res = {"reason": reason, "eval_window": [str(eval_start.date()), str(last.date())], "window_rows": int(len(window)),
           "challenger": {"log_loss": _logloss(y, pc), "auc": float(roc_auc_score(y, pc)) if len(set(y)) > 1 else None,
                          "trained_through": str(train_end.date())}}
    champ = load_model(store)
    if champ is not None and pd.Timestamp(champ[1]["trained_through"]) <= train_end:
        pi = champ[0]["classifier"].predict(window)
        res["incumbent"] = {"kind": "champion", "version": champ[1]["version"], "log_loss": _logloss(y, pi),
                            "auc": float(roc_auc_score(y, pi)) if len(set(y)) > 1 else None}
    elif champ is not None:
        res["incumbent"] = {"kind": "champion", "version": champ[1]["version"], "log_loss": None,
                            "note": "champion was trained into the evaluation window; not comparable - kept"}
    else:
        base = float(train["label"].mean())
        res["incumbent"] = {"kind": "base_rate", "log_loss": _logloss(y, np.full(len(y), base)), "base_rate": base}
    inc = res["incumbent"]["log_loss"]
    promote = inc is not None and res["challenger"]["log_loss"] < inc - float(rt["min_improvement"])
    quants = fit_quantiles(train, cfg, seed)
    meta = {"trained_through": str(train_end.date()), "train_rows": int(len(train)), "features": challenger.features,
            "params": challenger.params, "calibration": challenger.calibration, "retrain": res}
    version = save_model(store, cfg, {"classifier": challenger, "quantiles": quants}, meta,
                         status="challenger_rejected" if not promote else "candidate")
    res["version"] = version
    res["promoted"] = bool(promote)
    if promote:
        promote_version(store, version, reason=f"retrain ({reason}): beat {res['incumbent']['kind']} on log loss")
    store.set_meta("last_retrain", datetime.now(IST).isoformat(timespec="seconds"))
    _log_event(store, "retrain", version, json.dumps(res, default=str))
    return res


def _log_event(store, action: str, version: str, detail: str) -> None:
    with store.connect() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS model_events (ts TEXT, action TEXT, version TEXT, detail TEXT)")
        conn.execute("INSERT INTO model_events VALUES (?,?,?,?)",
                     (datetime.now(IST).isoformat(timespec="seconds"), action, version, detail))


def promote_version(store, version: str, reason: str = "manual") -> dict:
    from swing.models.registry import list_models, set_status

    models = {m["version"]: m for m in list_models(store)}
    if version not in models:
        raise KeyError(f"unknown model version {version}")
    for v, m in models.items():
        if m["status"] == "champion" and v != version:
            set_status(store, v, "retired")
    set_status(store, version, "champion")
    _log_event(store, "promote", version, reason)
    return {"champion": version, "reason": reason}


def rollback_to(store, version: str) -> dict:
    """Make ``version`` (a previously deployed model) the champion again."""
    from swing.models.registry import list_models, set_status

    models = {m["version"]: m for m in list_models(store)}
    if version not in models:
        raise KeyError(f"unknown model version {version}")
    if models[version]["status"] not in ("retired", "rolled_back", "champion"):
        raise ValueError(f"{version} was never deployed (status {models[version]['status']}); promote it instead")
    for v, m in models.items():
        if m["status"] == "champion" and v != version:
            set_status(store, v, "rolled_back")
    set_status(store, version, "champion")
    _log_event(store, "rollback", version, "manual rollback")
    return {"champion": version}
