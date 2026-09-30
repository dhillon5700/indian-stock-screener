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

_LATER = {
    "backtest": 3, "momentum": 4, "train": 5, "evaluate": 5,
    "daily": 6, "analyze": 6, "paper": 7,
}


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
