"""Run the momentum benchmark, compare with the swing backtest and NSE factor indices, save a report."""
from __future__ import annotations

import json
import uuid
from datetime import date, datetime
from typing import Optional

import numpy as np
import pandas as pd

from swing import DISCLAIMER
from swing.backtest.data import build_backtest_data
from swing.backtest.metrics import benchmark_stats, benchmarks, equity_stats, sanity_flags
from swing.backtest.runner import _json_default, _png, list_runs, load_run
from swing.common.config import Config
from swing.common.timeutil import IST
from swing.momentum.strategy import MomentumBacktest, price_matrices

SCHEMA = """CREATE TABLE IF NOT EXISTS momentum_runs (
    run_id TEXT PRIMARY KEY, created_at TEXT, summary_json TEXT, path TEXT)"""


def _curve(eq: pd.DataFrame) -> pd.Series:
    return pd.Series(eq["equity"].to_numpy(float), index=pd.to_datetime(eq["date"]))


def _factor_indices(store, cfg: Config, start: date, end: date) -> dict[str, pd.Series]:
    cap = float(cfg["portfolio"]["initial_capital"])
    out = {}
    for name in cfg["momentum"]["reference_indices"]:
        f = store.read_index(name)
        if f is None or f.empty:
            continue
        s = f.assign(date=pd.to_datetime(f["date"])).set_index("date")["close"].sort_index()
        s = s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
        if len(s):
            out[f"nse_{name}"] = cap * s / s.iloc[0]
    return out


def run_momentum(store, cfg: Config, start: Optional[date] = None, end: Optional[date] = None) -> dict:
    with store.connect() as conn:
        conn.execute(SCHEMA)
    data = build_backtest_data(store, cfg)
    closes, opens, turnover = price_matrices(data)
    m = store.query("SELECT symbol, start_date, end_date FROM universe_membership WHERE index_name = ?",
                    (cfg["universe"]["base_index"],))
    m["s"] = pd.to_datetime(m["start_date"])
    m["e"] = pd.to_datetime(m["end_date"]).fillna(pd.Timestamp("2100-01-01"))
    cap = float(cfg["portfolio"]["initial_capital"])
    res = {}
    for mode, tax in (("pre_tax", False), ("post_tax", True)):
        bt = MomentumBacktest(data, closes, opens, turnover, m, cfg, tax, start, end)
        r = bt.run()
        es = equity_stats(r["equity"], cfg, cap)
        tr = r["trades"]
        ts = {"trades": int(len(tr)), "win_rate": float((tr["pnl"] > 0).mean()) if len(tr) else None,
              "avg_holding_days": float(tr["holding_days"].mean()) if len(tr) else None,
              "total_charges": float(tr["charges"].sum()) if len(tr) else 0.0,
              "buys_per_year": r["buys"] / max((bt.end - bt.start).days / 365.25, 1e-9)}
        res[mode] = {"equity": r["equity"], "trades": tr, "equity_stats": es, "trade_stats": ts,
                     "tax_paid": r["tax_paid"], "gains_by_fy": r["gains_by_fy"],
                     "flags": sanity_flags({"trades": ts["trades"], "win_rate": ts["win_rate"] or 0}, es, cfg)}
        s0, e0 = bt.start, bt.end
    bench = benchmarks(data.regime, s0, e0, cfg)
    factor = _factor_indices(store, cfg, s0, e0)
    mom = _curve(res["post_tax"]["equity"])

    # swing comparison: latest stored backtest run over the same engine settings
    swing = None
    runs = list_runs(store)
    if runs:
        sw = load_run(store, runs[0]["run_id"])["summary"]
        best = max(sw["variants"], key=lambda v: v["cagr_post_tax"] if v["cagr_post_tax"] is not None else -9)
        head = next(v for v in sw["variants"] if v["variant"] == sw["headline"])
        swing = {"run_id": sw["run_id"], "period": sw["period"], "headline": head, "best": best}

    # does our implementation behave like NSE's momentum index?
    corr = {}
    mm = mom.resample("ME").last().pct_change().dropna()
    for k, s in factor.items():
        fm = s.resample("ME").last().pct_change().dropna()
        j = pd.concat([mm, fm], axis=1, join="inner").dropna()
        if len(j) > 12:
            corr[k] = {"monthly_return_correlation": float(j.corr().iloc[0, 1]), "months": int(len(j))}

    run_id = datetime.now(IST).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    out_dir = cfg.path("paths.reports_dir") / "momentum" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    for mode in ("pre_tax", "post_tax"):
        res[mode]["equity"].to_parquet(out_dir / f"equity_{mode}.parquet", index=False)
        res[mode]["trades"].to_parquet(out_dir / f"trades_{mode}.parquet", index=False)
    mc = cfg["momentum"]
    summary = {
        "disclaimer": DISCLAIMER, "run_id": run_id, "period": {"start": str(s0), "end": str(e0)},
        "rules": {"rebalance": mc["rebalance"], "lookback_months": list(mc["lookback_months"]),
                  "skip_recent_months": mc["skip_recent_months"], "hold_top_n": mc["hold_top_n"],
                  "exit_rank_below": mc["exit_rank_below"], "min_avg_turnover_cr": mc["min_avg_turnover_cr"],
                  "weighting": mc["weighting"], "rebalance_existing_to_equal": mc["rebalance_existing_to_equal"]},
        "pre_tax": {k: v for k, v in res["pre_tax"]["equity_stats"].items() if k != "monthly_returns"}
                   | {"trade_stats": res["pre_tax"]["trade_stats"], "flags": res["pre_tax"]["flags"]},
        "post_tax": res["post_tax"]["equity_stats"] | {"tax_paid": res["post_tax"]["tax_paid"],
                                                       "gains_by_fy": res["post_tax"]["gains_by_fy"],
                                                       "flags": res["post_tax"]["flags"]},
        "benchmarks": benchmark_stats(bench, cfg) | benchmark_stats(factor, cfg),
        "correlation_with_nse_indices": corr,
        "swing_comparison": swing,
        "notes": [
            "Ranks use closes up to the previous session; trades fill at the first session's open of each month.",
            "Point-in-time Nifty 500 universe (delisted and removed stocks included).",
            "Same charges and slippage as the swing backtest; post-tax applies STCG (<1 year) and LTCG (>1 year, "
            "above the yearly exemption) per financial year.",
            "NSE factor indices are price indices with no costs or tax; shown for context only.",
        ],
    }
    chart = _chart(mom, bench, factor, swing, store)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default))
    from swing.reports.render import render

    (out_dir / "report.html").write_text(render("momentum.html", data=summary, chart=chart))
    with store.connect() as conn:
        conn.execute("INSERT OR REPLACE INTO momentum_runs VALUES (?,?,?,?)",
                     (run_id, datetime.now(IST).isoformat(timespec="seconds"),
                      json.dumps(summary, default=_json_default), str(out_dir)))
    return summary


def _chart(mom: pd.Series, bench: dict, factor: dict, swing: Optional[dict], store) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(mom.index, mom, lw=2.2, color="tab:red", label="momentum (post-tax)")
    for k, col in (("nifty50_buy_hold_post_tax", "tab:blue"), ("fund_13pct_post_tax", "tab:green")):
        if k in bench:
            ax.plot(bench[k].index, bench[k], lw=1.4, color=col, label=k.replace("_", " "))
    for k, s in factor.items():
        ax.plot(s.index, s, lw=1, ls="--", label=f"{k} (price index, no costs)")
    if swing:
        run = load_run(store, swing["run_id"])
        p = f"{run['path']}/equity_post_tax_{swing['best']['variant'].replace('|', '__')}.parquet"
        try:
            eq = pd.read_parquet(p)
            ax.plot(pd.to_datetime(eq["date"]), eq["equity"], lw=1.2, color="tab:purple",
                    label=f"best swing variant (post-tax)")
        except FileNotFoundError:
            pass
    ax.set_yscale("log")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    ax.set_title("Equity (log scale), Rs 10 lakh start")
    return _png(fig)


def latest_momentum(store) -> Optional[dict]:
    with store.connect() as conn:
        conn.execute(SCHEMA)
    df = store.query("SELECT summary_json, path FROM momentum_runs ORDER BY created_at DESC LIMIT 1")
    if df.empty:
        return None
    return json.loads(df["summary_json"].iloc[0]) | {"report_path": df["path"].iloc[0] + "/report.html"}
