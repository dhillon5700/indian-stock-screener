"""Phase 5 orchestration: walk-forward evaluation, decision rule, final model, one holdout look."""
from __future__ import annotations

import json
import logging
import uuid
from datetime import date, datetime

import numpy as np
import pandas as pd

from swing import DISCLAIMER
from swing.backtest.data import build_backtest_data
from swing.backtest.engine import Backtester, Variant
from swing.backtest.metrics import benchmark_stats, benchmarks, equity_stats, trade_stats
from swing.backtest.runner import _json_default, _png
from swing.backtest.signal_study import study
from swing.common.config import Config
from swing.common.timeutil import IST
from swing.models.features import build_features, feature_inputs
from swing.models.registry import save_model
from swing.models.selection import expected_value
from swing.models.walkforward import fit_model, fit_quantiles, make_dataset, walk_forward, _prep_lgbm

log = logging.getLogger("swing.models")


def _auc(y, p) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan")


def calibration_table(y: np.ndarray, p: np.ndarray, width: float = 0.05) -> list[dict]:
    bins = np.floor(p / width) * width
    out = []
    for b in np.unique(bins):
        m = bins == b
        out.append({"bucket": f"{b:.2f}-{b + width:.2f}", "n": int(m.sum()), "predicted": float(p[m].mean()),
                    "actual": float(y[m].mean())})
    return out


def evaluate_predictions(pr: pd.DataFrame, ds: pd.DataFrame, cfg: Config) -> dict:
    y = pr["label"].to_numpy()
    out = {"rows": int(len(pr)), "base_rate": float(y.mean())}
    for m in ("p_lgbm", "p_logit"):
        p = pr[m].to_numpy()
        out[m] = {"auc_pooled": _auc(y, p), "brier": float(np.mean((p - y) ** 2)),
                  "auc_by_fold": {int(k): _auc(g["label"], g[m]) for k, g in pr.groupby("fold")},
                  "calibration": calibration_table(y, p)}
    reg = pr.merge(ds[["date", "symbol", "setup", "nifty_vs_sma200"]], on=["date", "symbol", "setup"], how="left")
    reg["regime"] = np.where(reg["nifty_vs_sma200"] > 0, "nifty_above_sma200", "nifty_below_sma200")
    out["by_regime"] = {k: {"n": int(len(g)), "hit_rate": float(g["label"].mean()), "auc_lgbm": _auc(g["label"], g["p_lgbm"])}
                        for k, g in reg.groupby("regime")}
    out["by_year"] = {int(k): {"n": int(len(g)), "hit_rate": float(g["label"].mean()),
                               "mean_r_net": float(g["r_net"].mean())} for k, g in pr.groupby("fold")}
    q = pr["p_lgbm"].rank(pct=True)
    out["top_decile_vs_rest"] = {"top_decile_mean_r_net": float(pr.loc[q > 0.9, "r_net"].mean()),
                                 "rest_mean_r_net": float(pr.loc[q <= 0.9, "r_net"].mean()),
                                 "top_decile_hit_rate": float(pr.loc[q > 0.9, "label"].mean())}
    cov = {}
    for c in [c for c in pr.columns if c.startswith(("mfe_atr_q", "mae_atr_q"))]:
        target, qq = c.split("_q")
        cov[c] = {"nominal": int(qq) / 100, "actual_below": float((pr[target] <= pr[c]).mean())}
    out["excursion_quantile_coverage"] = cov
    return out


def _shap(model, sample: pd.DataFrame, n: int) -> list[tuple[str, float]]:
    import shap

    X = _prep_lgbm(sample[model.features].head(n), model.cats)
    sv = shap.TreeExplainer(model.model).shap_values(X)
    sv = sv[1] if isinstance(sv, list) else sv
    imp = np.abs(sv).mean(axis=0)
    return sorted(zip(model.features, map(float, imp)), key=lambda t: -t[1])


def _portfolios(data, cfg: Config, preds: pd.DataFrame, start: date, end: date) -> dict:
    ml = cfg["ml"]["selection"]
    sig = data.signals.drop(columns=["p_win", "ev_pct"], errors="ignore").merge(
        preds[["date", "symbol", "setup", "p_lgbm"]].rename(columns={"p_lgbm": "p_win"}),
        on=["date", "symbol", "setup"], how="left")
    sig["ev_pct"] = expected_value(sig["p_win"], sig["atr"], sig["close"], sig["avg_turnover_cr"], cfg)
    data.signals = sig
    ev = cfg["backtest"]["exit_variants"][0]
    common = dict(name=ev["name"], target_r=ev["target_r"], trailing=None, partials=[],
                  stop_method=cfg["risk"]["default_stop_method"], regime_filter=True)
    rules = Variant(**common, tag="rules_only")
    mlv = Variant(**common, tag="rules_plus_ml", rank_by="ev", min_probability=float(ml["min_probability"]),
                  min_ev_pct=float(ml["min_ev_pct"]), top_n_per_day=int(ml["top_n_per_day"]))
    cap = float(cfg["portfolio"]["initial_capital"])
    out = {}
    for v in (rules, mlv):
        r = Backtester(data, cfg, v, apply_tax=True, start=start, end=end).run()
        es, ts = equity_stats(r["equity"], cfg, cap), trade_stats(r["trades"])
        out[v.tag] = {"cagr_post_tax": es.get("cagr"), "sharpe": es.get("sharpe"), "max_drawdown": es.get("max_drawdown"),
                      "avg_monthly_return": es.get("avg_monthly_return"), "trades": ts.get("trades", 0),
                      "win_rate": ts.get("win_rate"), "expectancy_r": ts.get("expectancy_r")}
    out["benchmarks"] = benchmark_stats(benchmarks(data.regime, start, end, cfg), cfg)
    from swing.momentum.strategy import MomentumBacktest, price_matrices

    c, o, t = price_matrices(data)
    m = data._membership
    mr = MomentumBacktest(data, c, o, t, m, cfg, True, start, end).run()
    me = equity_stats(mr["equity"], cfg, cap)
    out["momentum"] = {"cagr_post_tax": me.get("cagr"), "sharpe": me.get("sharpe"), "max_drawdown": me.get("max_drawdown")}
    return out


def train_and_evaluate(store, cfg: Config) -> dict:
    wf_cfg = cfg["ml"]["walk_forward"]
    data = build_backtest_data(store, cfg)
    m = store.query("SELECT symbol, start_date, end_date FROM universe_membership WHERE index_name = ?",
                    (cfg["universe"]["base_index"],))
    m["s"] = pd.to_datetime(m["start_date"])
    m["e"] = pd.to_datetime(m["end_date"]).fillna(pd.Timestamp("2100-01-01"))
    data._membership = m
    inp = feature_inputs(data, store, cfg)
    X = build_features(data.signals, inp, cfg)
    st = study(data, cfg, stop_method=cfg["ml"]["label"]["stop_method"], target_r=float(cfg["ml"]["label"]["target_r"]))
    ds = make_dataset(st, X, data.signals, data.sessions, cfg)
    hold = pd.Timestamp(wf_cfg["holdout_start"])
    pre = ds[ds["date"] < hold]

    wf = walk_forward(pre, data.sessions, cfg)
    pr = wf["predictions"]
    ev = evaluate_predictions(pr, ds, cfg)
    shap_top = _shap(wf["last"]["model"], wf["last"]["test"], int(cfg["ml"]["reports"]["shap_sample_size"]))[:15]
    oos_start = pd.Timestamp(f"{min(f['year'] for f in wf['folds'])}-01-01").date()
    oos_end = (hold - pd.Timedelta(days=1)).date()
    port = _portfolios(data, cfg, pr, oos_start, oos_end)

    # ---- pre-registered decision rule
    c1 = ev["p_lgbm"]["auc_pooled"] > ev["p_logit"]["auc_pooled"]
    big = [b for b in ev["p_lgbm"]["calibration"] if b["n"] >= 200]
    c2 = all(abs(b["predicted"] - b["actual"]) <= 0.05 for b in big)
    r, mlp = port["rules_only"], port["rules_plus_ml"]
    c3 = (mlp["cagr_post_tax"] or -9) > (r["cagr_post_tax"] or -9) and (mlp["sharpe"] or -9) > (r["sharpe"] or -9)
    decision = {"lgbm_beats_logit_auc": bool(c1), "calibration_within_5pts": bool(c2),
                "ml_portfolio_beats_rules": bool(c3), "accepted": bool(c1 and c2 and c3)}
    decision["verdict"] = ("ML accepted" if decision["accepted"] else
                           "ML does NOT beat rules-only after costs (pre-registered rule not met)")

    # ---- final model on everything before the holdout, then ONE holdout evaluation
    gap = int(cfg["ml"]["label"]["horizon_sessions"]) + int(cfg["ml"]["validation"]["embargo_sessions"])
    sess = pd.DatetimeIndex(pd.to_datetime(data.sessions))
    train_end = sess[max(sess.searchsorted(hold) - gap, 0)]
    final_train = ds[(ds["date"] >= pd.Timestamp(wf_cfg["first_train_start"])) & (ds["date"] <= train_end)]
    seed = int(cfg["meta"]["random_seed"])
    final = fit_model("lgbm", final_train, data.sessions, cfg, seed)
    quants = fit_quantiles(final_train, cfg, seed)
    hold_ds = ds[ds["date"] >= hold]
    holdout = {"rows": int(len(hold_ds))}
    if len(hold_ds):
        hp = hold_ds[["date", "symbol", "setup", "label", "r_net"]].copy()
        hp["p_lgbm"] = final.predict(hold_ds)
        holdout.update({"auc": _auc(hp["label"], hp["p_lgbm"]), "base_rate": float(hp["label"].mean()),
                        "calibration": calibration_table(hp["label"].to_numpy(), hp["p_lgbm"].to_numpy())})
        hport = _portfolios(data, cfg, hp, hold.date(), data.sessions[-1])
        holdout["portfolios"] = {k: v for k, v in hport.items() if k in ("rules_only", "rules_plus_ml", "momentum")}
        holdout["nifty_post_tax"] = hport["benchmarks"].get("nifty50_buy_hold_post_tax")
    store.set_meta("ml_holdout_evaluated", datetime.now(IST).isoformat(timespec="seconds"))

    meta = {"trained_through": str(train_end.date()), "train_rows": int(len(final_train)),
            "features": final.features, "params": final.params, "calibration": final.calibration,
            "label": cfg["ml"]["label"].to_dict(), "oos_auc_pooled": ev["p_lgbm"]["auc_pooled"],
            "decision": decision, "holdout": {k: v for k, v in holdout.items() if k != "calibration"}}
    version = save_model(store, cfg, {"classifier": final, "quantiles": quants}, meta, status="candidate")

    run_id = datetime.now(IST).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:4]
    out_dir = cfg.path("paths.reports_dir") / "ml" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    pr.to_parquet(out_dir / "oos_predictions.parquet", index=False)
    summary = {"disclaimer": DISCLAIMER, "run_id": run_id, "model_version": version,
               "dataset": {"rows": int(len(ds)), "pre_holdout_rows": int(len(pre)), "positives": float(ds["label"].mean()),
                           "features": len(final.features)},
               "folds": wf["folds"], "evaluation": ev, "shap_top": shap_top,
               "oos_window": {"start": str(oos_start), "end": str(oos_end)}, "portfolios_oos": port,
               "decision_rule": cfg["ml"]["decision_rule"], "decision": decision, "holdout": holdout}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default))
    from swing.reports.render import render

    (out_dir / "report.html").write_text(render("ml.html", data=summary, charts=_charts(ev, shap_top)))
    summary["report_path"] = str(out_dir / "report.html")
    return summary


def _charts(ev: dict, shap_top: list) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for m, col in (("p_lgbm", "tab:purple"), ("p_logit", "tab:grey")):
        cal = [b for b in ev[m]["calibration"] if b["n"] >= 50]
        ax.plot([b["predicted"] for b in cal], [b["actual"] for b in cal], "o-", color=col, label=m)
    ax.plot([0, 0.6], [0, 0.6], "k--", lw=0.8)
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("actual hit rate")
    ax.set_title("Calibration (out-of-sample, buckets with >= 50 signals)")
    ax.legend()
    cal_png = _png(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    names = [n for n, _ in shap_top][::-1]
    ax.barh(names, [v for _, v in shap_top][::-1], color="tab:purple")
    ax.set_title("Mean |SHAP| (last fold, out-of-sample rows)")
    return {"calibration_png": cal_png, "shap_png": _png(fig)}
