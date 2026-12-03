"""Daily pipeline: update -> quality -> scan -> momentum -> positions -> report -> notify.

Run after 16:30 IST (18:30 recommended, when NSE has published the day's files). On a
non-trading day it exits without doing anything unless forced. If a data source fails, the
update is retried ``pipeline.source_retries`` times, ``source_retry_wait_minutes`` apart;
after that the report is still produced from the latest good data, with warnings, and a
failure notification is sent.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import date, datetime
from typing import Callable, Optional

import pandas as pd

from swing import DISCLAIMER
from swing.common.config import Config
from swing.common.timeutil import IST
from swing.data.calendar import TradingCalendar
from swing.pipeline.momentum_live import live_momentum
from swing.pipeline.notify import notify
from swing.pipeline.positions import PositionsError, load_positions
from swing.pipeline.regime import regime_summary
from swing.pipeline.status import positions_status
from swing.tracking.predictions import log_predictions

log = logging.getLogger("swing.pipeline")

WATCHLIST_COLUMNS = ["symbol", "company_name", "setup", "close", "level", "stop", "target", "risk_pct", "reward_pct",
                     "rr", "qty", "value", "rs_rank", "sector", "cap_bucket", "setup_hit_rate", "setup_mean_r_net",
                     "notes", "tradingview"]


def _setup_stats(store) -> dict:
    """Each setup's historical record from the latest backtest's signal study."""
    from swing.backtest.runner import list_runs, load_run

    runs = list_runs(store)
    if not runs:
        return {}
    ss = load_run(store, runs[0]["run_id"])["summary"].get("signal_study", {})
    return ss.get("by_setup", {}) or {}


def _critical_failure(summary: dict) -> Optional[str]:
    """Failures that justify a retry: NSE files for the latest session not out yet, or core steps failing."""
    steps = summary.get("steps", {})
    for name in ("bhavcopy", "stocks", "indices", "reference"):
        if steps.get(name, {}).get("status") == "failed":
            return f"{name} failed: {steps[name]['detail']}"
    det = steps.get("bhavcopy", {}).get("detail") or {}
    if isinstance(det, dict) and det.get("not_yet_published"):
        return f"NSE bhavcopy not yet published for {det['not_yet_published']}"
    return None


def run_daily(ctx, force: bool = False, skip_update: bool = False, sleep: Callable[[float], None] = time.sleep,
              notify_fn: Callable = notify) -> dict:
    from swing import services

    cfg: Config = ctx.cfg
    pc = cfg["pipeline"]
    now = ctx.clock()
    cal = TradingCalendar.from_store(ctx.store, cfg)
    today = now.date()
    if not force and pc["skip_holidays"] and not cal.is_trading_day(today):
        return {"disclaimer": DISCLAIMER, "skipped": f"{today} is not an NSE trading day"}
    warnings, update = [], None
    if not skip_update:
        tries = int(pc["source_retries"])
        for attempt in range(tries + 1):
            update = services.update_data(ctx)
            problem = _critical_failure(update)
            if not problem:
                break
            if attempt < tries:
                log.warning("update problem (%s); retrying in %s min", problem, pc["source_retry_wait_minutes"])
                sleep(float(pc["source_retry_wait_minutes"]) * 60)
        else:
            warnings.append(f"data update still incomplete after {tries} retries: {problem}")
            notify_fn(cfg, "failure", "Swing daily: data problem", problem)
        for f in update.get("failures", []):
            warnings.append(f"update step {f['step']} failed: {f['error']}")
    cal = TradingCalendar.from_store(ctx.store, cfg)
    have = ctx.store.bhavcopy_dates()
    d = max(x for x in have if x <= cal.latest_completed_session(now)) if have else cal.latest_completed_session(now)
    if now.timetz().replace(tzinfo=None) < datetime.strptime(pc["earliest_run_ist"], "%H:%M").time():
        warnings.append(f"run before {pc['earliest_run_ist']} IST: using {d}, today's session is not final yet")

    surv = services.survivorship(ctx)
    if surv["warning"]:
        warnings.append(surv["warning"])
    try:
        q = services.get_quality(ctx)
        errs = q["summary"]["by_severity"].get("error", 0)
        if errs:
            warnings.append(f"{errs} data-quality error(s) in the latest report (see /swing/quality)")
    except services.NotReadyError:
        q = None
    from swing.models.registry import load_model

    champion = load_model(ctx.store)
    if champion is None:
        warnings.append("no accepted ML model: swing setups are an unproven watchlist, shown without probabilities")

    scan = services.scan(ctx, d)
    breadth = None
    reg = regime_summary(ctx.store, cfg, d, breadth)
    try:
        positions = load_positions(cfg)
    except PositionsError as exc:
        warnings.append(f"positions file invalid: {exc}")
        positions = pd.DataFrame(columns=list(pc["positions_columns"]))
    mom = live_momentum(ctx.store, cfg, d, positions, cal, reg)
    status = positions_status(ctx.store, cfg, positions, d, cal)
    for s in status:
        for a in s.get("alerts", []):
            warnings.append(f"{s['symbol']} ({s['strategy']}): {a}")

    stats = _setup_stats(ctx.store)
    scores = None
    if champion is not None and scan["signals"]:
        from swing.models.scoring import score_signals

        frame = _scan_frame(ctx, d)
        sc = score_signals(ctx.store, cfg, frame)
        if sc is not None:
            scores = {"by_key": {(sy, se): (float(pp), float(ee)) for sy, se, pp, ee in
                                 zip(frame["symbol"], frame["setup"], sc["p"], sc["ev_pct"])},
                      "model_version": sc["model_version"], "trained_through": sc["trained_through"]}
    capital = float(pc["account_capital"])
    risk_amt = float(cfg["portfolio"]["risk_per_trade"]) * capital
    max_val = float(cfg["portfolio"]["max_position_frac"]) * capital
    watch = []
    for i, r in enumerate(scan["signals"]):
        risk_ps = r["entry_ref"] - r["stop"]
        qty = int(min(risk_amt // risk_ps, max_val // r["entry_ref"])) if risk_ps > 0 else 0
        st = stats.get(r["setup"], {})
        notes = [r["notes"]] if r["notes"] else []
        if not reg["above_sma200"]:
            notes.append("regime filter: Nifty below SMA200 (the backtested rules take no new longs)")
        watch.append({
            "symbol": r["symbol"], "company_name": r.get("company_name"), "setup": r["setup"], "close": r["close"],
            "level": r["level"], "stop": r["stop"], "target": r["target"], "risk_pct": r["risk_pct"],
            "reward_pct": r["reward_pct"], "rr": r["reward_pct"] / r["risk_pct"] if r["risk_pct"] else None,
            "qty": qty, "value": qty * r["entry_ref"], "rs_rank": r["rs_rank"], "sector": r["sector"],
            "cap_bucket": r["cap_bucket"], "setup_hit_rate": st.get("hit_rate"), "setup_mean_r_net": st.get("mean_r_net"),
            "notes": "; ".join(n for n in notes if n),
            "tradingview": pc["tradingview_url"].format(symbol=r["symbol"]),
            "p_win": None if scores is None else scores["by_key"].get((r["symbol"], r["setup"]), (None, None))[0],
            "ev_pct": None if scores is None else scores["by_key"].get((r["symbol"], r["setup"]), (None, None))[1],
            "model": None if scores is None else f"{scores['model_version']} (trained through {scores['trained_through']})"})
    log_predictions(ctx.store, "daily", [{"signal_date": d, "symbol": w["symbol"], "setup": w["setup"], "p_win": w["p_win"],
                                          "entry_ref": w["close"], "stop": w["stop"], "target": w["target"]}
                                         for w in watch], None if scores is None else scores["model_version"],
                    int(cfg["risk"]["time_stop_sessions"]))
    tracking = _tracking(ctx, cfg, d, warnings, notify_fn)

    report = {
        "disclaimer": DISCLAIMER, "date": str(d), "generated_at": datetime.now(IST).isoformat(timespec="seconds"),
        "warnings": warnings, "regime": reg, "momentum": mom, "positions": status,
        "watchlist": watch, "watchlist_note": ("Swing setups: unproven. In backtests 2020-2026 these setups had no edge "
                                               "after costs and the ML layer was not accepted. For research/watching only."),
        "scan_summary": scan["summary"], "quality": q["summary"] if q else None,
        "update": {k: update[k] for k in ("run_id", "status", "duration_seconds", "latest_session")} if update else None,
        "model": None if champion is None else champion[1].get("version"),
        "tracking": tracking,
    }
    paths = _write_outputs(cfg, report)
    report["outputs"] = paths
    with ctx.store.connect() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS daily_runs (date TEXT PRIMARY KEY, generated_at TEXT, report_json TEXT)")
        conn.execute("INSERT OR REPLACE INTO daily_runs VALUES (?,?,?)",
                     (str(d), report["generated_at"], json.dumps(report, default=str)))
    notify_fn(cfg, "shortlist", f"Swing daily {d}", _text_summary(report))
    return report


def _text_summary(r: dict) -> str:
    m = r["momentum"]
    lines = [f"Regime: {r['regime']['momentum_rule']}; {r['regime']['swing_rule']}"]
    if m["rebalance_at_next_open"] and m["orders"]:
        lines.append(f"Momentum rebalance at next open: sell {[o['symbol'] for o in m['orders']['sell']]}, "
                     f"buy {[o['symbol'] for o in m['orders']['buy']]}")
    else:
        lines.append(f"Momentum: next rebalance after month end; {len(m['holdings'])} holdings tracked")
    lines.append(f"Swing watchlist (unproven): {[w['symbol'] for w in r['watchlist']]}")
    lines += [f"! {w}" for w in r["warnings"][:10]]
    return "\n".join(lines)


def _write_outputs(cfg: Config, report: dict) -> dict:
    from swing.reports.render import render

    out = cfg.path("paths.reports_dir") / "daily" / report["date"]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report["watchlist"], columns=WATCHLIST_COLUMNS).to_csv(out / "watchlist.csv", index=False)
    m = report["momentum"]
    orders = ([dict(o, side="SELL") for o in m["orders"]["sell"]] + [dict(o, side="BUY") for o in m["orders"]["buy"]]
              if m["orders"] else [])
    pd.DataFrame(orders).to_csv(out / "momentum_orders.csv", index=False)
    pd.DataFrame(m["top"]).to_csv(out / "momentum_ranks.csv", index=False)
    pd.DataFrame(report["positions"]).to_csv(out / "positions_status.csv", index=False)
    html = render("daily.html", base="/swing", data=report)
    (out / "report.html").write_text(html, encoding="utf-8")
    (cfg.path("paths.reports_dir") / "daily_latest.html").write_text(html, encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    return {"dir": str(out), "html": str(out / "report.html")}


def _scan_frame(ctx, d: date) -> pd.DataFrame:
    """The day's signals with the full indicator context (the scan endpoint trims columns)."""
    from swing.scanner.scan import scan_date

    cfg, store = ctx.cfg, ctx.store
    cal = TradingCalendar.from_store(store, cfg)
    res = scan_date(store, cfg, d, store.query("SELECT * FROM universe_membership"),
                    store.query("SELECT symbol, company_name, industry FROM symbols"),
                    store.read_index(cfg["indicators"]["rs_benchmark"]), cal)
    return res["signals"].assign(date=pd.Timestamp(d))


def _tracking(ctx, cfg: Config, d: date, warnings: list, notify_fn) -> dict:
    """Phase 7 hooks: resolve outcomes, paper books, dashboard + drift, retrain when due."""
    from swing.tracking.dashboard import dashboard
    from swing.tracking.outcomes import resolve_outcomes
    from swing.tracking.paper import paper_trading
    from swing.tracking.retrain import retrain, retrain_due

    out = {"outcomes": resolve_outcomes(ctx.store, cfg, d)}
    paper = paper_trading(ctx.store, cfg, d) if cfg["tracking"]["paper"]["enabled"] else None
    dash = dashboard(ctx.store, cfg, d, include_features=True, paper=paper)
    out["alerts"] = dash["alerts"]
    for a in dash["alerts"]:
        warnings.append(a)
    if dash["alerts"]:
        notify_fn(cfg, "drift", f"Swing drift alert {d}", "\n".join(dash["alerts"]))
    due = retrain_due(ctx.store, cfg, ctx.clock().date(), bool(dash["alerts"]))
    if due:
        try:
            res = retrain(ctx.store, cfg, due)
            out["retrain"] = {k: res[k] for k in ("reason", "version", "promoted", "challenger", "incumbent")}
            if res["promoted"]:
                warnings.append(f"new champion model {res['version']} promoted ({due})")
        except Exception as exc:
            warnings.append(f"retraining failed: {type(exc).__name__}: {exc}")
    with ctx.store.connect() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS tracking_runs (date TEXT PRIMARY KEY, dashboard_json TEXT, paper_json TEXT)")
        conn.execute("INSERT OR REPLACE INTO tracking_runs VALUES (?,?,?)",
                     (str(d), json.dumps(dash, default=str), json.dumps(paper, default=str)))
    out["paper"] = dash.get("paper")
    return out


def latest_report(store) -> Optional[dict]:
    with store.connect() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS daily_runs (date TEXT PRIMARY KEY, generated_at TEXT, report_json TEXT)")
    df = store.query("SELECT report_json FROM daily_runs ORDER BY date DESC LIMIT 1")
    return None if df.empty else json.loads(df["report_json"].iloc[0])
