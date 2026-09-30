"""CLI: ``python -m swing.main <command>``.

Calls the same service functions as the ``/swing`` endpoints. Commands from
later phases are listed but report that they are not built yet.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date

from swing import DISCLAIMER

_LATER: dict = {}


def _print(payload: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, default=str))
        return
    print(f"\n{DISCLAIMER}\n")
    surv = payload.get("survivorship") or {}
    if surv.get("warning"):
        print(f"!! {surv['warning']}\n")


def _print_update(s: dict) -> None:
    print(f"run {s['run_id']}  status={s['status']}  latest_session={s['latest_session']}  "
          f"duration={s['duration_seconds']}s  nse_requests={s['nse_requests']}")
    for name, st in s["steps"].items():
        detail = st["detail"]
        if isinstance(detail, dict):
            detail = {k: (v if not isinstance(v, list) or len(v) <= 8 else f"{len(v)} items") for k, v in detail.items()}
        print(f"  {name:<20} {st['status']:<7} {st['seconds']:>7.1f}s  {detail}")
    for f in s["failures"]:
        print(f"  FAILURE {f['step']}: {f['error']}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m swing.main", description=DISCLAIMER)
    p.add_argument("--json", action="store_true", help="print raw JSON")
    sub = p.add_subparsers(dest="command", required=True)

    u = sub.add_parser("update-data", help="incremental data update")
    u.add_argument("--bhavcopy-full", action="store_true", help="backfill every bhavcopy / F&O ban day since history.start_date")
    u.add_argument("--symbols", help="comma-separated symbols (smoke tests)")
    un = sub.add_parser("universe", help="point-in-time Nifty 500")
    un.add_argument("--date", type=date.fromisoformat)
    sub.add_parser("quality", help="latest data quality report")
    an = sub.add_parser("analyze", help="single-stock analysis, e.g. analyze TATAMOTORS")
    an.add_argument("symbol")
    an.add_argument("--date", type=date.fromisoformat)
    dl = sub.add_parser("daily", help="daily pipeline: update, quality, scan, momentum, positions, report")
    dl.add_argument("--force", action="store_true", help="run even on a non-trading day")
    dl.add_argument("--skip-update", action="store_true", help="use the stored data as is")
    tr = sub.add_parser("train", help="walk-forward ML evaluation, decision rule, final model, one holdout look")
    tr.add_argument("--force-holdout", action="store_true", help="re-run even though the holdout was already used")
    tr.add_argument("--retrain", action="store_true", help="champion-vs-challenger retrain on the latest data")
    sub.add_parser("evaluate", help="show the latest ML evaluation and the model registry")
    md = sub.add_parser("models", help="list registered models; promote or roll back")
    md.add_argument("--promote", metavar="VERSION")
    md.add_argument("--rollback", metavar="VERSION")
    sub.add_parser("tracking", help="resolve outcomes; live vs expected, drift alerts, paper books")
    sub.add_parser("paper", help="paper-trading results of the live strategies")
    mo = sub.add_parser("momentum", help="momentum benchmark vs swing and NSE factor indices")
    mo.add_argument("--start", type=date.fromisoformat)
    mo.add_argument("--end", type=date.fromisoformat)
    bt = sub.add_parser("backtest", help="rule-based backtest grid (exit variants x stops x regime)")
    bt.add_argument("--variant", help="comma-separated exit variants (default: all)")
    bt.add_argument("--stop", help="atr,structure (default: both)")
    bt.add_argument("--regime", help="on,off (default: both)")
    bt.add_argument("--start", type=date.fromisoformat)
    bt.add_argument("--end", type=date.fromisoformat)
    bt.add_argument("--refresh", action="store_true", help="rebuild the cached signal history")
    bt.add_argument("--experiment", help="run a pre-registered experiment from config `experiments`")
    sc = sub.add_parser("scan", help="setups on a date (default: latest session)")
    sc.add_argument("--date", type=date.fromisoformat)
    sc.add_argument("--symbols", help="comma-separated symbols")
    sv = sub.add_parser("serve", help="Stock Screener UI + /swing API on one port")
    sv.add_argument("--port", type=int, default=8501)
    sv.add_argument("--host", default="127.0.0.1")
    for cmd in _LATER:
        sub.add_parser(cmd, help=f"(Phase {_LATER[cmd]})")

    args = p.parse_args(argv)
    if args.command in _LATER:
        print(f"'{args.command}' arrives in Phase {_LATER[args.command]}; not built yet.")
        return 2
    if args.command == "serve":
        import uvicorn

        uvicorn.run("swing.server:app", host=args.host, port=args.port)
        return 0

    from swing import services
    from swing.common.logging_setup import setup_logging

    ctx = services.build_context()
    setup_logging(ctx.cfg)
    try:
        if args.command == "update-data":
            syms = [s.strip().upper() for s in args.symbols.split(",")] if args.symbols else None
            out = services.update_data(ctx, bhavcopy_full=args.bhavcopy_full, symbols=syms)
            _print(out, args.json)
            if not args.json:
                _print_update(out)
            return 0 if out["status"] == "ok" else 1
        if args.command == "universe":
            out = services.get_universe(ctx, args.date)
            _print(out, args.json)
            if not args.json:
                print(f"{out['index']} on {out['date']}: {out['count']} members  {out['by_cap_bucket']}")
                for m in out["members"][:20]:
                    print(f"  {m['symbol']:<14} {m['cap_bucket']:<9} {m['sector']}")
                if out["count"] > 20:
                    print(f"  ... {out['count'] - 20} more (use --json)")
            return 0
        if args.command == "analyze":
            try:
                out = services.analyze(ctx, args.symbol, args.date)
            except services.SymbolNotFoundError as exc:
                print(f"{exc}. Did you mean: {', '.join(exc.suggestions) or 'no close matches'}?", file=sys.stderr)
                return 4
            _print(out, args.json)
            if not args.json:
                from swing.pipeline.analyze import text_report

                print(text_report(out))
            return 0
        if args.command == "daily":
            out = services.daily(ctx, force=args.force, skip_update=args.skip_update)
            _print(out, args.json)
            if not args.json:
                if out.get("skipped"):
                    print(out["skipped"])
                    return 0
                from swing.pipeline.daily import _text_summary

                print(f"daily report {out['date']}")
                print(_text_summary(out))
                print(f"  report: {out['outputs']['html']}")
            return 0
        if args.command == "train" and args.retrain:
            out = services.retrain_now(ctx, "manual (CLI)")
            _print(out, args.json)
            if not args.json:
                print(f"retrain -> {out['version']}  promoted={out['promoted']}")
                print(f"  window {out['eval_window']} ({out['window_rows']} signals)")
                print(f"  challenger {out['challenger']}")
                print(f"  incumbent  {out['incumbent']}")
            return 0
        if args.command == "train":
            out = services.train(ctx, args.force_holdout)
            _print(out, args.json)
            if not args.json:
                e, d = out["evaluation"], out["decision"]
                print(f"ML run {out['run_id']}  model {out['model_version']}  dataset {out['dataset']}")
                for m in ("p_lgbm", "p_logit"):
                    print(f"  {m:<8} pooled AUC {e[m]['auc_pooled']:.3f}  by fold "
                          f"{ {k: round(v, 3) for k, v in e[m]['auc_by_fold'].items()} }  Brier {e[m]['brier']:.4f}")
                p = out["portfolios_oos"]
                for k in ("rules_only", "rules_plus_ml", "momentum"):
                    print(f"  OOS {k:<14} CAGR post-tax {100 * (p[k]['cagr_post_tax'] or 0):.1f}%  Sharpe {p[k]['sharpe'] or 0:.2f}")
                print(f"  top SHAP: {[n for n, _ in out['shap_top'][:8]]}")
                print(f"  DECISION: {d}")
                h = out["holdout"]
                print(f"  HOLDOUT (once): rows {h['rows']}  AUC {h.get('auc', float('nan')):.3f}  "
                      f"portfolios { {k: round(100 * (v['cagr_post_tax'] or 0), 1) for k, v in h.get('portfolios', {}).items()} }")
                print(f"  report: {out['report_path']}")
            return 0
        if args.command == "models" and (args.promote or args.rollback):
            out = (services.promote_model(ctx, args.promote) if args.promote
                   else services.rollback_model(ctx, args.rollback))
            print(json.dumps(out, indent=2, default=str))
            return 0
        if args.command == "tracking":
            out = services.tracking(ctx)
            _print(out, args.json)
            if not args.json:
                pr = out["predictions"]
                print(f"tracking {out['as_of']}: {pr['total']} logged, {pr['open']} open, {pr['closed']} closed {pr['by_source']}")
                if "live" in out:
                    lv = out["live"]
                    print(f"  live hit rate {lv['hit_rate']:.0%} vs expected {lv['expected_hit_rate']:.0%}; mean {lv['mean_r']:+.2f}R; "
                          f"rolling {lv['rolling_hit_rate']:.0%} / {lv['rolling_expectancy_r']:+.2f}R; max DD {lv['max_drawdown_r']:.1f}R")
                fd = out.get("feature_drift", {})
                print(f"  feature PSI (recent {fd.get('recent_signals')} signals since {fd.get('recent_from')}): "
                      f"{ {k: round(v, 3) for k, v in fd.get('psi', {}).items() if v == v} }")
                for k, b in (out.get("paper") or {}).items():
                    print(f"  paper {k}: {b}")
                for a in out["alerts"] or ["no alerts"]:
                    print(f"  ALERT: {a}" if a != "no alerts" else "  no alerts")
            return 0
        if args.command == "paper":
            out = services.paper(ctx)
            _print(out, args.json)
            if not args.json:
                print(f"paper trading from {out['start_date']} as of {out['as_of']}: {out['status']}")
                for k, b in out.get("books", {}).items():
                    print(f"  {k}: return {100 * (b.get('total_return') or 0):.2f}%  maxDD {100 * (b.get('max_drawdown') or 0):.2f}%  "
                          f"trades {b.get('trades')}  open today {b.get('open_positions_today')}")
            return 0
        if args.command in ("evaluate", "models"):
            out = services.models(ctx)
            _print(out, args.json)
            if not args.json:
                for mdl in out["models"]:
                    md = mdl["metadata"]
                    head = f"  {mdl['version']:<14} {mdl['status']:<19} trained through {md.get('trained_through')}  "
                    if "retrain" in md:
                        rt, inc = md["retrain"], md["retrain"]["incumbent"]
                        print(head + f"retrain ({rt['reason']}): log loss {rt['challenger']['log_loss']:.4f} vs "
                              f"{inc['kind']} {inc['log_loss'] if inc['log_loss'] is None else round(inc['log_loss'], 4)} "
                              f"on {rt['eval_window'][0]}..{rt['eval_window'][1]}")
                    else:
                        print(head + f"OOS AUC {md.get('oos_auc_pooled', float('nan')):.3f}  "
                              f"decision {md.get('decision', {}).get('verdict')}")
            return 0
        if args.command == "momentum":
            out = services.momentum(ctx, True, args.start, args.end)
            _print(out, args.json)
            if not args.json:
                p, q = out["post_tax"], out["pre_tax"]
                print(f"momentum {out['run_id']}  {out['period']['start']} .. {out['period']['end']}")
                print(f"  CAGR pre-tax {100 * q['cagr']:.1f}%  post-tax {100 * p['cagr']:.1f}%  avg month "
                      f"{100 * p['avg_monthly_return']:.2f}%  maxDD {100 * p['max_drawdown']:.1f}%  Sharpe {p['sharpe']:.2f}")
                sw = out["swing_comparison"]
                if sw:
                    print(f"  swing best {sw['best']['variant']}: CAGR post-tax {100 * sw['best']['cagr_post_tax']:.1f}%")
                for k, b in out["benchmarks"].items():
                    print(f"  {k:<32} CAGR {100 * b['cagr']:.1f}%  maxDD {100 * b['max_drawdown']:.1f}%")
                for k, c in out["correlation_with_nse_indices"].items():
                    print(f"  correlation with {k}: {c['monthly_return_correlation']:.2f} over {c['months']} months")
                print(f"  yearly (post-tax): { {k: round(100 * v, 1) for k, v in p['yearly_returns'].items()} }")
            return 0
        if args.command == "backtest" and args.experiment:
            out = services.experiment(ctx, args.experiment)
            _print(out, args.json)
            if not args.json:
                sel, pre = out["selection_results"], out["pre_registered"]
                print(f"experiment {out['experiment']}  selection {pre['selection']['start']}..{pre['selection']['end']}")
                print(f"  {'variant':<16}{'trades':>7}{'win':>6}{'expR':>7}{'CAGR post':>11}{'Sharpe':>8}{'maxDD':>8}{'avg mo':>8}")
                for k, r in sel.items():
                    p = r["post_tax"]
                    print(f"  {k:<16}{p['trades']:>7}{100 * (p['win_rate'] or 0):>5.0f}%{(p['expectancy_r'] or 0):>7.3f}"
                          f"{100 * p['cagr']:>10.1f}%{p['sharpe']:>8.2f}{100 * p['max_drawdown']:>7.1f}%"
                          f"{100 * p['avg_monthly_return']:>7.2f}%")
                n = out["selection_benchmarks"]["nifty50_buy_hold_post_tax"]
                print(f"  {'nifty50 (post-tax)':<16}{'':>7}{'':>6}{'':>7}{100 * n['cagr']:>10.1f}%{n['sharpe']:>8.2f}{100 * n['max_drawdown']:>7.1f}%")
                print(f"  eligible (Sharpe > baseline): {out['eligible']}")
                for k, r in out["validation_results"].items():
                    p = r["post_tax"]
                    print(f"  validation {k:<16} CAGR post-tax {100 * p['cagr']:.1f}%  Sharpe {p['sharpe']:.2f}  trades {p['trades']}")
                print(f"  VERDICT: {out['verdict']}")
            return 0
        if args.command == "backtest":
            out = services.backtest(
                ctx, args.variant.split(",") if args.variant else None, args.stop.split(",") if args.stop else None,
                None if args.regime is None else [x == "on" for x in args.regime.split(",")],
                args.start, args.end, args.refresh)
            _print(out, args.json)
            if not args.json:
                print(f"backtest {out['run_id']}  {out['period']['start']} .. {out['period']['end']}  "
                      f"headline {out['headline']}")
                print(f"  {'variant':<36}{'trades':>7}{'win':>6}{'PF':>6}{'expR':>7}{'CAGR pre':>10}{'CAGR post':>10}"
                      f"{'avg mo':>8}{'maxDD':>8}{'Sharpe':>8}")
                for v in out["variants"]:
                    f = lambda x, p=True: "-" if x is None else (f"{100 * x:.1f}%" if p else f"{x:.2f}")
                    print(f"  {v['variant']:<36}{v['trades']:>7}{f(v['win_rate']):>6}{f(v['profit_factor'], False):>6}"
                          f"{f(v['expectancy_r'], False):>7}{f(v['cagr_pre_tax']):>10}{f(v['cagr_post_tax']):>10}"
                          f"{f(v['avg_month_post_tax']):>8}{f(v['max_drawdown']):>8}{f(v['sharpe'], False):>8}"
                          + (f"  FLAGS: {v['flags']}" if v["flags"] else ""))
                for k, b in out["benchmarks"].items():
                    print(f"  benchmark {k:<26} CAGR {100 * b['cagr']:.1f}%  maxDD {100 * b['max_drawdown']:.1f}%")
                print(f"  report: {ctx.cfg.path('paths.reports_dir') / 'backtests' / out['run_id'] / 'report.html'}")
            return 0
        if args.command == "scan":
            syms = [s.strip().upper() for s in args.symbols.split(",")] if args.symbols else None
            out = services.scan(ctx, args.date, syms)
            _print(out, args.json)
            if not args.json:
                s = out["summary"]
                print(f"scan {out['scan_date']}: {s['members']} members, {s['trend_pass']} pass the trend filter, "
                      f"{s['signals']} setup(s) {s['by_setup']}")
                if s["no_bar_on_date"]:
                    print(f"  no bar on this date for {len(s['no_bar_on_date'])} member(s): {s['no_bar_on_date'][:10]}")
                print(f"  {'symbol':<12}{'setup':<12}{'close':>10}{'stop':>10}{'target':>10}{'risk':>7}{'RS':>6}  sector / notes")
                for r in out["signals"]:
                    print(f"  {r['symbol']:<12}{r['setup']:<12}{r['close']:>10.2f}{r['stop']:>10.2f}{r['target']:>10.2f}"
                          f"{r['risk_pct']:>7.1%}{r['rs_rank']:>6.0f}  {r['sector']}  {r['notes']}")
            return 0
        if args.command == "quality":
            out = services.get_quality(ctx)
            _print(out, args.json)
            if not args.json:
                s = out["summary"]
                print(f"run {out['run_id']}: {s['n_issues']} issues {s['by_severity']}  report: {s.get('report_path')}")
                for k, v in sorted(s.get("by_check", {}).items()):
                    print(f"  {k:<40} {v}")
            return 0
    except services.NotReadyError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    return 1


if __name__ == "__main__":
    sys.exit(main())
