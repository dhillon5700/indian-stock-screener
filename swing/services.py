"""Service functions shared by the CLI (``swing.main``) and the API (``swing.api``).

Both entry points call these; neither contains business logic of its own.
Every result dict carries the disclaimer.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Callable, Optional

import pandas as pd

from swing import DISCLAIMER
from swing.common.config import Config, load_config
from swing.common.timeutil import now_ist
from swing.data.calendar import TradingCalendar
from swing.data.nse_http import NSEHttp
from swing.data.sources.base import DataSource
from swing.data.store import Store
from swing.data.universe import ChangeLogError, load_change_log, survivorship_status, universe_on
from swing.data.update import UpdateOptions, Updater


class NotReadyError(RuntimeError):
    """Requested data has not been built yet (run update-data first)."""


@dataclass
class Context:
    cfg: Config
    store: Store
    http: NSEHttp
    stock_source: DataSource
    index_source: DataSource
    clock: Callable[[], datetime] = field(default=now_ist)


def build_context(
    cfg: Optional[Config] = None,
    http: Optional[NSEHttp] = None,
    stock_source: Optional[DataSource] = None,
    index_source: Optional[DataSource] = None,
    clock: Callable[[], datetime] = now_ist,
) -> Context:
    cfg = cfg or load_config()
    store = Store(cfg)
    http = http or NSEHttp(cfg)
    if stock_source is None or index_source is None:
        from swing.data.sources.yfinance_source import YFinanceSource

        yf_src = YFinanceSource(cfg)
        stock_source = stock_source or yf_src
        index_source = index_source or yf_src
    return Context(cfg, store, http, stock_source, index_source, clock)


def _clean(obj):
    """Make results JSON-safe: NaN/NaT -> None, numpy scalars -> Python."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        obj = obj.item()
    if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
        return None
    if obj is pd.NaT:
        return None
    return obj


def _wrap(payload: dict) -> dict:
    return _clean({"disclaimer": DISCLAIMER, **payload})


# ---------------------------------------------------------------- Phase 1
def update_data(ctx: Context, bhavcopy_full: bool = False, symbols: Optional[list[str]] = None) -> dict:
    updater = Updater(ctx.cfg, ctx.store, ctx.http, ctx.stock_source, ctx.index_source, clock=ctx.clock)
    return _wrap(updater.run(UpdateOptions(bhavcopy_full=bhavcopy_full, symbols=symbols)))


def survivorship(ctx: Context) -> dict:
    try:
        log_df = load_change_log(ctx.cfg.path("paths.index_changes_csv"), list(ctx.cfg["universe"]["indices"]))
    except ChangeLogError:
        log_df = None
    return survivorship_status(ctx.cfg, log_df)


def get_universe(ctx: Context, on: Optional[date] = None) -> dict:
    membership = ctx.store.query("SELECT * FROM universe_membership")
    if membership.empty:
        raise NotReadyError("universe not built yet: run `python -m swing.main update-data` first")
    if on is None:
        cal = TradingCalendar.from_store(ctx.store, ctx.cfg)
        on = cal.latest_completed_session(ctx.clock())
    meta = ctx.store.query("SELECT symbol, company_name, industry FROM symbols")
    df = universe_on(membership, meta, on, ctx.cfg)
    return _wrap({
        "date": str(on),
        "index": ctx.cfg["universe"]["base_index"],
        "count": int(len(df)),
        "by_cap_bucket": {k: int(v) for k, v in df["cap_bucket"].value_counts().items()},
        "members": df.to_dict("records"),
        "survivorship": survivorship(ctx),
    })


def get_quality(ctx: Context, max_issues: int = 500) -> dict:
    runs = ctx.store.query(
        "SELECT run_id, finished_at, status, summary_json FROM update_log WHERE kind='update' "
        "ORDER BY finished_at DESC LIMIT 20")
    for r in runs.itertuples(index=False):
        summary = json.loads(r.summary_json)
        q = summary.get("steps", {}).get("quality")
        if q and q.get("status") == "ok":
            issues = ctx.store.query(
                "SELECT symbol, date, check_name, severity, detail FROM data_quality_issues WHERE run_id = ? "
                "ORDER BY CASE severity WHEN 'error' THEN 0 WHEN 'warn' THEN 1 ELSE 2 END, symbol, date LIMIT ?",
                (r.run_id, max_issues))
            return _wrap({"run_id": r.run_id, "finished_at": r.finished_at, "summary": q["detail"],
                          "issues": issues.to_dict("records"), "survivorship": survivorship(ctx)})
    raise NotReadyError("no quality report yet: run `python -m swing.main update-data` first")


def last_update(ctx: Context) -> Optional[dict]:
    runs = ctx.store.query(
        "SELECT summary_json FROM update_log WHERE kind='update' ORDER BY finished_at DESC LIMIT 1")
    return None if runs.empty else json.loads(runs["summary_json"].iloc[0])


# ---------------------------------------------------------------- Phase 2
SCAN_COLUMNS = ["symbol", "company_name", "setup", "close", "level", "entry_ref", "stop", "stop_atr",
                "stop_structure", "target", "risk_pct", "reward_pct", "risk_ok", "atr", "rsi", "volume_ratio",
                "rs_rank", "avg_turnover_cr", "pct_from_high52", "cap_bucket", "sector",
                "sessions_to_results", "fno_ban", "notes", "features"]


def scan(ctx: Context, on: Optional[date] = None, symbols: Optional[list[str]] = None) -> dict:
    """Setups on ``on`` (default: latest completed session) across the point-in-time universe."""
    from swing.scanner.scan import scan_date

    membership = ctx.store.query("SELECT * FROM universe_membership")
    if membership.empty:
        raise NotReadyError("universe not built yet: run `python -m swing.main update-data` first")
    bench = ctx.store.read_index(ctx.cfg["indicators"]["rs_benchmark"])
    if bench is None or bench.empty:
        raise NotReadyError("benchmark index missing: run update-data first")
    cal = TradingCalendar.from_store(ctx.store, ctx.cfg)
    requested = on
    if on is None:
        on = cal.latest_completed_session(ctx.clock())
    elif not cal.is_trading_day(on):
        on = cal.previous_session(on)
    meta = ctx.store.query("SELECT symbol, company_name, industry FROM symbols")
    res = scan_date(ctx.store, ctx.cfg, on, membership, meta, bench, cal, symbols)
    sig = res["signals"]
    rows = sig[[c for c in SCAN_COLUMNS if c in sig.columns]].to_dict("records") if not sig.empty else []
    return _wrap({"requested_date": str(requested) if requested else None, "scan_date": str(on),
                  "summary": res["summary"], "signals": rows, "survivorship": survivorship(ctx),
                  "note": "Entry reference = signal-day close; the backtest enters at the next open. "
                          "Setups only: probabilities arrive with the Phase 5 model."})


# ---------------------------------------------------------------- Phase 3
def backtest(ctx: Context, variants: Optional[list[str]] = None, stops: Optional[list[str]] = None,
             regimes: Optional[list[bool]] = None, start: Optional[date] = None, end: Optional[date] = None,
             refresh: bool = False) -> dict:
    """Run the rule-based backtest grid (or a filtered part of it) and store the run."""
    from swing.backtest.runner import run_suite

    if ctx.store.query("SELECT COUNT(*) AS n FROM universe_membership")["n"].iloc[0] == 0:
        raise NotReadyError("universe not built yet: run `python -m swing.main update-data` first")
    return _wrap(run_suite(ctx.store, ctx.cfg, variants, stops, regimes, start, end, refresh))


def backtest_runs(ctx: Context) -> dict:
    from swing.backtest.runner import list_runs

    return _wrap({"runs": list_runs(ctx.store)})


def backtest_result(ctx: Context, run_id: str) -> Optional[dict]:
    from swing.backtest.runner import load_run

    r = load_run(ctx.store, run_id)
    return None if r is None else _wrap(r["summary"] | {"report_path": r["path"] + "/report.html"})


# ---------------------------------------------------------------- Phase 4
def momentum(ctx: Context, run: bool = False, start: Optional[date] = None, end: Optional[date] = None) -> dict:
    """Latest momentum benchmark results (``run=True`` computes a new run first)."""
    from swing.momentum.runner import latest_momentum, run_momentum

    if run:
        return _wrap(run_momentum(ctx.store, ctx.cfg, start, end))
    got = latest_momentum(ctx.store)
    if got is None:
        raise NotReadyError("no momentum run yet: run `python -m swing.main momentum` or POST /swing/momentum")
    return _wrap(got)



def experiment(ctx: Context, name: str) -> dict:
    """Run a pre-registered experiment from ``experiments.<name>`` in config.yaml."""
    from swing.backtest.experiments import run_experiment, run_momentum_experiment

    if name.startswith("momentum"):
        return _wrap(run_momentum_experiment(ctx.store, ctx.cfg, name))
    return _wrap(run_experiment(ctx.store, ctx.cfg, name))


# ---------------------------------------------------------------- Phase 5
def train(ctx: Context, force_holdout: bool = False) -> dict:
    """Walk-forward evaluation, pre-registered decision, final model + one holdout evaluation."""
    from swing.models.train import train_and_evaluate

    done = ctx.store.get_meta("ml_holdout_evaluated")
    if done and not force_holdout:
        raise NotReadyError(f"the holdout was already evaluated on {done}; re-running would reuse it. "
                            "Pass force_holdout=True (CLI: --force-holdout) only if you accept that.")
    return _wrap(train_and_evaluate(ctx.store, ctx.cfg))


def models(ctx: Context) -> dict:
    from swing.models.registry import list_models

    return _wrap({"models": list_models(ctx.store)})


# ---------------------------------------------------------------- Phase 6
def daily(ctx: Context, force: bool = False, skip_update: bool = False) -> dict:
    from swing.pipeline.daily import run_daily

    return _wrap(run_daily(ctx, force=force, skip_update=skip_update))


def shortlist(ctx: Context) -> dict:
    from swing.pipeline.daily import latest_report

    r = latest_report(ctx.store)
    if r is None:
        raise NotReadyError("no daily report yet: run `python -m swing.main daily` or POST /swing/daily")
    return _wrap(r)


def get_positions(ctx: Context) -> dict:
    from swing.pipeline.positions import load_positions

    df = load_positions(ctx.cfg)
    return _wrap({"positions": df.assign(entry_date=df["entry_date"].astype(str)).to_dict("records") if len(df) else []})


def put_positions(ctx: Context, rows: list[dict]) -> dict:
    from swing.pipeline.positions import save_positions

    df = save_positions(ctx.cfg, rows)
    return _wrap({"saved": int(len(df)), "path": str(ctx.cfg.path("paths.positions_file"))})



class SymbolNotFoundError(LookupError):
    def __init__(self, symbol: str, suggestions: list[str]) -> None:
        super().__init__(f"unknown NSE symbol {symbol!r}")
        self.symbol, self.suggestions = symbol, suggestions


def analyze(ctx: Context, symbol: str, on: Optional[date] = None) -> dict:
    from swing.pipeline.analyze import SymbolNotFound, analyze as run

    try:
        return _wrap(run(ctx, symbol, on))
    except SymbolNotFound as exc:
        raise SymbolNotFoundError(exc.symbol, exc.suggestions) from exc


# ---------------------------------------------------------------- Phase 7
def _latest_session(ctx: Context) -> date:
    cal = TradingCalendar.from_store(ctx.store, ctx.cfg)
    have = ctx.store.bhavcopy_dates()
    d = cal.latest_completed_session(ctx.clock())
    return max([x for x in have if x <= d], default=d)


def tracking(ctx: Context, refresh: bool = True) -> dict:
    """Resolve outcomes and return the tracking dashboard (with paper books and drift alerts)."""
    from swing.tracking.dashboard import dashboard
    from swing.tracking.outcomes import resolve_outcomes
    from swing.tracking.paper import paper_trading

    d = _latest_session(ctx)
    res = resolve_outcomes(ctx.store, ctx.cfg, d) if refresh else None
    paper = paper_trading(ctx.store, ctx.cfg, d)
    out = dashboard(ctx.store, ctx.cfg, d, include_features=True, paper=paper)
    out["outcomes_resolved_now"] = res
    return _wrap(out)


def paper(ctx: Context) -> dict:
    from swing.tracking.paper import paper_trading

    return _wrap(paper_trading(ctx.store, ctx.cfg, _latest_session(ctx)))


def promote_model(ctx: Context, version: str) -> dict:
    from swing.tracking.retrain import promote_version

    return _wrap(promote_version(ctx.store, version, reason="manual promote"))


def rollback_model(ctx: Context, version: str) -> dict:
    from swing.tracking.retrain import rollback_to

    return _wrap(rollback_to(ctx.store, version))


def retrain_now(ctx: Context, reason: str = "manual") -> dict:
    from swing.tracking.retrain import retrain

    return _wrap(retrain(ctx.store, ctx.cfg, reason))
