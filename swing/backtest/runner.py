"""Backtest suite: every exit variant x stop method x regime setting, pre- and post-tax,
with benchmarks, saved under ``storage/reports/backtests/<run_id>/``."""
from __future__ import annotations

import base64
import io
import json
import logging
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from swing import DISCLAIMER
from swing.backtest.data import build_backtest_data
from swing.backtest.engine import Backtester, Variant
from swing.backtest.metrics import (
    benchmark_stats, benchmarks, by_group, equity_stats, sanity_flags, trade_stats,
)
from swing.common.config import Config
from swing.common.timeutil import IST

log = logging.getLogger("swing.backtest")

SCHEMA = """CREATE TABLE IF NOT EXISTS backtest_runs (
    run_id TEXT PRIMARY KEY, created_at TEXT, params_json TEXT, summary_json TEXT, path TEXT)"""


def variants(cfg: Config, names=None, stops=None, regimes=None) -> list[Variant]:
    out = []
    for ev in cfg["backtest"]["exit_variants"]:
        if names and ev["name"] not in names:
            continue
        for sm in cfg["risk"]["stop_methods"]:
            if stops and sm not in stops:
                continue
            for rg in cfg["backtest"]["regime_filter_variants"]:
                if regimes is not None and rg not in regimes:
                    continue
                out.append(Variant(ev["name"], ev["target_r"], ev["trailing"].to_dict() if ev["trailing"] else None,
                                   [p.to_dict() for p in ev["partials"]], sm, bool(rg)))
    return out


def headline_label(cfg: Config) -> str:
    ev = cfg["backtest"]["exit_variants"][0]["name"]
    return f"{ev}|{cfg['risk']['default_stop_method']}|regime_on"


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _charts(results: dict, bench: dict[str, pd.Series], headline: str) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 5))
    for label, r in results.items():
        eq = r["post_tax"]["equity"]
        s = pd.Series(eq["equity"].to_numpy(), index=pd.to_datetime(eq["date"]))
        ax.plot(s.index, s, lw=2.2 if label == headline else 0.7, alpha=1 if label == headline else 0.35,
                label=f"{label} (post-tax)" if label == headline else None, color="tab:purple" if label == headline else "grey")
    for k, style in (("nifty50_buy_hold_post_tax", "tab:blue"), ("fund_13pct_post_tax", "tab:green")):
        if k in bench:
            ax.plot(bench[k].index, bench[k], color=style, lw=1.5, label=k.replace("_", " "))
    ax.set_yscale("log")
    ax.set_title("Equity (log scale): headline variant in purple, other variants grey")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    eq_png = _png(fig)

    h = results[headline]["post_tax"]["equity_stats"]["monthly_returns"]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    vals = np.array(list(h.values())) * 100
    ax.hist(vals, bins=30, color="tab:purple", alpha=0.8)
    ax.axvline(0, color="k", lw=0.8)
    ax.axvline(3, color="tab:green", ls="--", lw=1, label="goal 3%/month")
    ax.set_title(f"Monthly returns, {headline} (post-tax, %)")
    ax.legend(fontsize=8)
    return {"equity_png": eq_png, "monthly_png": _png(fig)}


def run_suite(store, cfg: Config, names=None, stops=None, regimes=None, start: Optional[date] = None,
              end: Optional[date] = None, refresh: bool = False) -> dict:
    with store.connect() as conn:
        conn.execute(SCHEMA)
    data = build_backtest_data(store, cfg, refresh=refresh)
    vs = variants(cfg, names, stops, regimes)
    if not vs:
        raise ValueError("no backtest variant matches the filters")
    run_id = datetime.now(IST).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    out_dir = cfg.path("paths.reports_dir") / "backtests" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = float(cfg["portfolio"]["initial_capital"])
    results, table = {}, []
    s0 = e0 = None
    for v in vs:
        r = {}
        for mode, tax in (("pre_tax", False), ("post_tax", True)):
            bt = Backtester(data, cfg, v, apply_tax=tax, start=start, end=end)
            s0, e0 = bt.start, bt.end
            res = bt.run()
            ts, es = trade_stats(res["trades"]), equity_stats(res["equity"], cfg, cap)
            r[mode] = {"trades": res["trades"], "equity": res["equity"], "trade_stats": ts, "equity_stats": es,
                       "skips": res["skips"], "tax_paid": res["tax_paid"], "flags": sanity_flags(ts, es, cfg)}
        tr = r["pre_tax"]["trades"]
        r["by_setup"] = by_group(tr, "setup")
        r["by_regime"] = by_group(tr, "regime")
        r["by_exit_year"] = by_group(tr.assign(year=pd.to_datetime(tr["exit_date"]).dt.year), "year") if len(tr) else {}
        if tr.empty:
            log.warning("backtest %s produced no trades", v.label)
        results[v.label] = r
        pre, post = r["pre_tax"], r["post_tax"]
        table.append({
            "variant": v.label, "trades": pre["trade_stats"].get("trades", 0),
            "win_rate": pre["trade_stats"].get("win_rate"), "profit_factor": pre["trade_stats"].get("profit_factor"),
            "expectancy_r": pre["trade_stats"].get("expectancy_r"), "avg_holding": pre["trade_stats"].get("avg_holding_sessions"),
            "cagr_pre_tax": pre["equity_stats"].get("cagr"), "cagr_post_tax": post["equity_stats"].get("cagr"),
            "avg_month_post_tax": post["equity_stats"].get("avg_monthly_return"),
            "pct_positive_months": post["equity_stats"].get("pct_positive_months"),
            "max_drawdown": post["equity_stats"].get("max_drawdown"), "sharpe": post["equity_stats"].get("sharpe"),
            "sortino": post["equity_stats"].get("sortino"), "tax_paid": post["tax_paid"],
            "flags": pre["flags"] + post["flags"],
        })
        tr.drop(columns="features", errors="ignore").to_parquet(out_dir / f"trades_{v.label.replace('|', '__')}.parquet", index=False)
        post["equity"].to_parquet(out_dir / f"equity_post_tax_{v.label.replace('|', '__')}.parquet", index=False)
        pre["equity"].to_parquet(out_dir / f"equity_pre_tax_{v.label.replace('|', '__')}.parquet", index=False)
        log.info("backtest %s: %d trades, CAGR post-tax %.1f%%", v.label, table[-1]["trades"],
                 100 * (table[-1]["cagr_post_tax"] or 0))
    bench = benchmarks(data.regime, s0, e0, cfg)
    from swing.backtest.signal_study import study, summarize

    st = study(data, cfg, stop_method=cfg["risk"]["default_stop_method"])
    st = st[(pd.to_datetime(st["date"]) >= pd.Timestamp(s0)) & (pd.to_datetime(st["date"]) <= pd.Timestamp(e0))]
    st.to_parquet(out_dir / "signal_study.parquet", index=False)
    head = headline_label(cfg) if headline_label(cfg) in results else vs[0].label
    charts = _charts(results, bench, head)
    hr = results[head]
    summary = {
        "disclaimer": DISCLAIMER, "run_id": run_id, "period": {"start": str(s0), "end": str(e0)},
        "signals_in_history": int(len(data.signals)), "cache_key": data.cache_key,
        "headline": head, "variants": table,
        "headline_detail": {
            "pre_tax": {k: v for k, v in hr["pre_tax"]["equity_stats"].items() if k != "monthly_returns"} |
                       {"trade_stats": hr["pre_tax"]["trade_stats"]},
            "post_tax": {k: v for k, v in hr["post_tax"]["equity_stats"].items()} | {"tax_paid": hr["post_tax"]["tax_paid"]},
            "by_setup": hr["by_setup"], "by_regime": hr["by_regime"], "by_exit_year": hr["by_exit_year"],
            "skips": hr["pre_tax"]["skips"],
        },
        "benchmarks": benchmark_stats(bench, cfg),
        "signal_study": summarize(st),
        "goal": {"monthly_return_target": [0.03, 0.04],
                 "headline_avg_monthly_post_tax": hr["post_tax"]["equity_stats"].get("avg_monthly_return")},
        "notes": _notes(cfg),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default))
    from swing.reports.render import render

    (out_dir / "report.html").write_text(render("backtest.html", data=summary, charts=charts))
    with store.connect() as conn:
        conn.execute("INSERT OR REPLACE INTO backtest_runs VALUES (?,?,?,?,?)",
                     (run_id, datetime.now(IST).isoformat(timespec="seconds"),
                      json.dumps({"names": names, "stops": stops, "regimes": regimes, "start": str(s0), "end": str(e0)}),
                      json.dumps(summary, default=_json_default), str(out_dir)))
    return summary


def _notes(cfg: Config) -> list[str]:
    pf = cfg["portfolio"]
    return [
        "Signals: trend-filter passes on days the stock was a point-in-time Nifty 500 member; entry at the next open.",
        f"Sizing: {float(pf['risk_per_trade']):.0%} risk per trade, max {int(pf['max_open_positions'])} positions, "
        f"{int(pf['max_per_sector'])} per sector, {float(pf['max_position_frac']):.0%} of equity per stock, no leverage "
        "(with 2xATR stops the 20% cap usually binds, so ~5 full positions use all the cash).",
        "When more signals than free slots: setup priority, then RS rank (rules-only baseline; Phase 5 ranks by EV).",
        "Trades are closed at the close before a demerger / arrangement / rights ex-date (not price-adjusted).",
        "Costs: STT, exchange, SEBI, stamp, GST, DP and slippage on every leg; STCG paid at each FY end (post-tax).",
        "Signal study: every signal traded on its own (next-open entry, default stop, target_r target, time stop, "
        "round-trip costs) to measure each setup's edge independently of slot allocation.",
        "The final 6 months are reported with everything else here; Phase 5 keeps them as the untouched ML holdout.",
    ]


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, (pd.Timestamp, date, datetime)):
        return str(o)[:10]
    return str(o)


def list_runs(store) -> list[dict]:
    with store.connect() as conn:
        conn.execute(SCHEMA)
    df = store.query("SELECT run_id, created_at, params_json, path FROM backtest_runs ORDER BY created_at DESC")
    return df.to_dict("records")


def load_run(store, run_id: str) -> Optional[dict]:
    with store.connect() as conn:
        conn.execute(SCHEMA)
    df = store.query("SELECT summary_json, path FROM backtest_runs WHERE run_id = ?", (run_id,))
    if df.empty:
        return None
    return {"summary": json.loads(df["summary_json"].iloc[0]), "path": df["path"].iloc[0]}
