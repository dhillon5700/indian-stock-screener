"""Pre-registered backtest experiments (``experiments.<name>`` in config.yaml).

The variants, date splits and decision rule are fixed in config (and committed) before a run.
This module runs every variant on the ``selection`` window, applies the decision rule
mechanically, runs the chosen variant (and the baseline and Nifty) on ``validation``, and
never touches ``holdout``.
"""
from __future__ import annotations

import json
import uuid
from datetime import date, datetime

import numpy as np
import pandas as pd

from swing import DISCLAIMER
from swing.backtest.data import build_backtest_data
from swing.backtest.engine import Backtester, Variant
from swing.backtest.metrics import benchmark_stats, benchmarks, equity_stats, trade_stats
from swing.backtest.runner import _json_default
from swing.common.config import Config
from swing.common.timeutil import IST
from swing.momentum.strategy import daily_momentum_ranks, price_matrices


def _variant(cfg: Config, tag: str, spec: dict, base: dict) -> Variant:
    s = {**base, **spec}
    ev = next(e for e in cfg["backtest"]["exit_variants"] if e["name"] == s.get("exit", base["exit"]))
    return Variant(
        ev["name"], s.get("target_r", ev["target_r"]), ev["trailing"].to_dict() if ev["trailing"] else None,
        [p.to_dict() for p in ev["partials"]], s.get("stop_method", base["stop_method"]),
        bool(s.get("regime_filter", base["regime_filter"])), time_stop=s.get("time_stop_sessions"),
        atr_mult=s.get("atr_stop_multiple"), min_turnover_cr=s.get("min_turnover_cr"),
        momentum_rank_max=s.get("momentum_rank_max"), tag=tag)


def _metrics(data, cfg, v: Variant, start: date, end: date) -> dict:
    cap = float(cfg["portfolio"]["initial_capital"])
    out = {}
    for mode, tax in (("pre_tax", False), ("post_tax", True)):
        r = Backtester(data, cfg, v, apply_tax=tax, start=start, end=end).run()
        es, ts = equity_stats(r["equity"], cfg, cap), trade_stats(r["trades"])
        out[mode] = {"cagr": es.get("cagr"), "sharpe": es.get("sharpe"), "max_drawdown": es.get("max_drawdown"),
                     "avg_monthly_return": es.get("avg_monthly_return"), "trades": ts.get("trades", 0),
                     "win_rate": ts.get("win_rate"), "expectancy_r": ts.get("expectancy_r"),
                     "profit_factor": ts.get("profit_factor")}
    return out


def run_experiment(store, cfg: Config, name: str) -> dict:
    ex = cfg["experiments"][name]
    data = build_backtest_data(store, cfg)
    # momentum rank on each signal day (data up to that day only)
    closes, _, turnover = price_matrices(data)
    from swing.data.universe import membership_mask

    m = store.query("SELECT index_name, symbol, start_date, end_date FROM universe_membership")
    member = membership_mask(m, cfg["universe"]["base_index"], closes.index, list(closes.columns))
    ranks = daily_momentum_ranks(closes, turnover, member, cfg)
    long = ranks.stack().rename("mom_rank").reset_index().rename(columns={"level_0": "date", "level_1": "symbol"})
    long.columns = ["date", "symbol", "mom_rank"]
    data.signals = data.signals.drop(columns=["mom_rank"], errors="ignore").merge(long, on=["date", "symbol"], how="left")

    base_spec = ex["baseline"].to_dict()
    specs = {"baseline": {}} | {k: v.to_dict() for k, v in ex["variants"].items()}
    variants = {k: _variant(cfg, k, s, base_spec) for k, s in specs.items()}
    sel = ex["selection"]
    s0, e0 = pd.Timestamp(sel["start"]).date(), pd.Timestamp(sel["end"]).date()
    selection = {k: _metrics(data, cfg, v, s0, e0) for k, v in variants.items()}
    b_sel = benchmark_stats(benchmarks(data.regime, s0, e0, cfg), cfg)

    base_sharpe = selection["baseline"]["post_tax"]["sharpe"]
    eligible = {k: r for k, r in selection.items() if k != "baseline"
                and r["post_tax"]["sharpe"] is not None and r["post_tax"]["sharpe"] > base_sharpe}
    chosen = max(eligible, key=lambda k: eligible[k]["post_tax"]["cagr"]) if eligible else None

    val = ex["validation"]
    s1, e1 = pd.Timestamp(val["start"]).date(), pd.Timestamp(val["end"]).date()
    validation, verdict = {}, None
    b_val = benchmark_stats(benchmarks(data.regime, s1, e1, cfg), cfg)
    if chosen:
        validation = {k: _metrics(data, cfg, variants[k], s1, e1) for k in ("baseline", chosen)}
        c, b = validation[chosen]["post_tax"]["cagr"], validation["baseline"]["post_tax"]["cagr"]
        n = b_val["nifty50_buy_hold_post_tax"]["cagr"]
        accepted = c is not None and c > b and c > n
        verdict = {"chosen": chosen, "accepted": bool(accepted),
                   "validation_cagr_post_tax": c, "baseline_cagr_post_tax": b, "nifty_cagr_post_tax": n,
                   "reason": ("beats baseline and Nifty on validation" if accepted else
                              "does not beat both the baseline and Nifty on validation")}
    else:
        verdict = {"chosen": None, "accepted": False,
                   "reason": "no variant beat the baseline's post-tax Sharpe on the selection window"}

    run_id = f"{name}_{datetime.now(IST).strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:4]}"
    out = {"disclaimer": DISCLAIMER, "experiment": name, "run_id": run_id,
           "pre_registered": {k: (v.to_dict() if hasattr(v, "to_dict") else v) for k, v in ex.items()},
           "selection_results": selection, "selection_benchmarks": b_sel,
           "eligible": sorted(eligible), "validation_results": validation, "validation_benchmarks": b_val,
           "verdict": verdict, "holdout": "not run (reserved for Phase 5)"}
    d = cfg.path("paths.reports_dir") / "experiments"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{run_id}.json").write_text(json.dumps(out, indent=2, default=_json_default))
    return out



def run_momentum_experiment(store, cfg: Config, name: str) -> dict:
    """Pre-registered momentum variants: selection -> decision rule -> validation (holdout untouched)."""
    from swing.momentum.strategy import MomentumBacktest, price_matrices

    ex = cfg["experiments"][name]
    data = build_backtest_data(store, cfg)
    closes, opens, turnover = price_matrices(data)
    m = store.query("SELECT symbol, start_date, end_date FROM universe_membership WHERE index_name = ?",
                    (cfg["universe"]["base_index"],))
    m["s"] = pd.to_datetime(m["start_date"])
    m["e"] = pd.to_datetime(m["end_date"]).fillna(pd.Timestamp("2100-01-01"))
    cap = float(cfg["portfolio"]["initial_capital"])
    specs = {"momentum": {}} | {k: v.to_dict() for k, v in ex["variants"].items()}

    def run(spec: dict, a: date, b: date) -> dict:
        r = MomentumBacktest(data, closes, opens, turnover, m, cfg, True, a, b, overrides=spec).run()
        es = equity_stats(r["equity"], cfg, cap)
        return {"cagr": es.get("cagr"), "sharpe": es.get("sharpe"), "max_drawdown": es.get("max_drawdown"),
                "avg_monthly_return": es.get("avg_monthly_return"), "trades": int(len(r["trades"]))}

    sel = ex["selection"]
    s0, e0 = pd.Timestamp(sel["start"]).date(), pd.Timestamp(sel["end"]).date()
    selection = {k: run(v, s0, e0) for k, v in specs.items()}
    base = selection["momentum"]
    eligible = {k: r for k, r in selection.items() if k != "momentum" and r["max_drawdown"] > base["max_drawdown"]}
    chosen = max(eligible, key=lambda k: eligible[k]["sharpe"] if eligible[k]["sharpe"] is not None else -9) \
        if eligible else None
    val = ex["validation"]
    s1, e1 = pd.Timestamp(val["start"]).date(), pd.Timestamp(val["end"]).date()
    validation = {"momentum": run({}, s1, e1)}
    if chosen:
        validation[chosen] = run(specs[chosen], s1, e1)
        c, b = validation[chosen], validation["momentum"]
        accepted = (c["sharpe"] or -9) > (b["sharpe"] or -9) and c["max_drawdown"] > b["max_drawdown"]
        verdict = {"chosen": chosen, "accepted": bool(accepted),
                   "reason": "better Sharpe and smaller drawdown than plain momentum on validation" if accepted
                   else "not better on both Sharpe and drawdown on validation"}
    else:
        verdict = {"chosen": None, "accepted": False, "reason": "no variant reduced the selection-window drawdown"}
    holdout = None
    if verdict["accepted"]:
        h = ex["holdout"]
        hs = pd.Timestamp(h["start"]).date()
        he = pd.Timestamp(h["end"]).date() if h["end"] else data.sessions[-1]
        holdout = {"momentum": run({}, hs, he), chosen: run(specs[chosen], hs, he)}
    out = {"disclaimer": DISCLAIMER, "experiment": name,
           "pre_registered": {k: (v.to_dict() if hasattr(v, "to_dict") else v) for k, v in ex.items()},
           "selection_results": selection, "eligible": sorted(eligible), "validation_results": validation,
           "verdict": verdict, "holdout": holdout or "not run (no variant accepted)"}
    d = cfg.path("paths.reports_dir") / "experiments"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}_{datetime.now(IST).strftime('%Y%m%dT%H%M%S')}.json").write_text(
        json.dumps(out, indent=2, default=_json_default))
    return out
