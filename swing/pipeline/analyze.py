"""Single-stock analysis on demand (Phase 6b): ``analyze <SYMBOL>``.

Everything is computed as of the latest completed session (or ``on``) from data cut at that
date. A stock outside the tracked universe is built on the fly from the stored NSE bhavcopy
and NSE split/bonus announcements. No probability is ever shown without a model version: while
no model is accepted (Phase 5 verdict), setups are reported without one.
"""
from __future__ import annotations

import difflib
import logging
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from swing import DISCLAIMER
from swing.common.config import Config
from swing.common.symbols import normalize_symbol
from swing.data.calendar import TradingCalendar
from swing.data.corporate_actions import adjust_from_bhavcopy
from swing.data.universe import make_canonicalizer, universe_on
from swing.scanner.scan import stops_and_targets, symbol_history
from swing.scanner.trend import explain

log = logging.getLogger("swing.analyze")


class SymbolNotFound(LookupError):
    def __init__(self, symbol: str, suggestions: list[str]) -> None:
        super().__init__(f"unknown NSE symbol {symbol!r}")
        self.symbol, self.suggestions = symbol, suggestions


def _known_symbols(store) -> dict[str, str]:
    """symbol -> company name (tracked symbols plus everything in the latest bhavcopy)."""
    names = dict(store.query("SELECT symbol, COALESCE(company_name, '') AS n FROM symbols").itertuples(index=False))
    days = sorted(store.bhavcopy_dates())
    if days:
        b = store.read_bhavcopy(None, days[-1], days[-1])
        for s in b["symbol"].unique():
            names.setdefault(s, "")
    return names


def resolve_symbol(store, cfg: Config, raw: str, d: date) -> tuple[str, list[str]]:
    """(symbol trading today, notes). Raises SymbolNotFound with close matches."""
    sym = normalize_symbol(raw)
    notes = []
    known = _known_symbols(store)
    if sym in known:
        return sym, notes
    changes = store.query("SELECT old_symbol, new_symbol, change_date FROM symbol_changes")
    hit = changes[changes["old_symbol"] == sym].sort_values("change_date")
    if not hit.empty:
        new = make_canonicalizer(changes)(sym, date(1900, 1, 1))
        if new in known:
            notes.append(f"{sym} now trades as {new} (renamed {hit['change_date'].iloc[-1]})")
            return new, notes
    cutoff = float(cfg["analyze"]["fuzzy_cutoff"])
    by_sym = difflib.get_close_matches(sym, list(known), n=int(cfg["analyze"]["max_suggestions"]), cutoff=cutoff)
    by_name = [s for s, n in known.items() if n and sym.lower() in n.lower()][: int(cfg["analyze"]["max_suggestions"])]
    raise SymbolNotFound(sym, list(dict.fromkeys(by_name + by_sym)))


def _frame(store, cfg: Config, sym: str) -> tuple[Optional[pd.DataFrame], str]:
    f = store.read_stock(sym)
    if f is not None and not f.empty:
        return f, "tracked"
    rows = store.read_bhavcopy([sym])
    if rows.empty:
        return None, "none"
    rows = rows[rows["series"].isin(list(cfg["universe"]["keep_series"]))]
    order = {"EQ": 0, "RR": 0, "IV": 0, "BE": 1, "BZ": 2}
    rows = rows.assign(_r=rows["series"].map(order).fillna(9)).sort_values(["date", "_r"]).drop_duplicates("date")
    ann = store.query("SELECT symbol, ex_date, ratio FROM corporate_actions WHERE symbol = ? AND kind IN "
                      "('split', 'bonus') AND source IN ('nse_announcement', 'override')", (sym,))
    return adjust_from_bhavcopy(rows.drop(columns="_r").reset_index(drop=True), ann), "built_from_bhavcopy"


def _nearest(ind: pd.DataFrame, cfg: Config) -> list[dict]:
    """What would trigger each setup from here (as of the last row)."""
    s, last = cfg["setups"], ind.iloc[-1]
    out = []
    b = s["breakout"]
    n = int(b["lookback_high_sessions"])
    lvl = float(ind["high"].tail(n).max())
    vol_need = float(b["min_volume_ratio"]) * float(ind["volume"].tail(n).mean())
    out.append({"setup": "breakout", "trigger": f"close above {lvl:.2f} ({lvl / last['close'] - 1:+.1%}) on volume "
                f">= {vol_need:,.0f} shares, closing in the top {100 - 100 * float(b['min_close_location']):.0f}% "
                "of the day's range", "distance_pct": lvl / last["close"] - 1})
    p = s["pullback"]
    for e in p["ema_periods"]:
        ema = float(last[f"ema{int(e)}"])
        out.append({"setup": f"pullback (EMA{int(e)})",
                    "trigger": f"a dip to within {float(p['touch_tolerance']):.0%} of EMA{int(e)} ({ema:.2f}, "
                               f"{ema / last['close'] - 1:+.1%}) then a bullish close above the prior day's high, "
                               f"RSI {p['rsi_min']}-{p['rsi_max']} (now {last['rsi']:.0f})",
                    "distance_pct": ema / last["close"] - 1})
    v = s["vcp"]
    ns, nl = int(v["short_range_sessions"]), int(v["long_range_sessions"])
    rs = (ind["high"].tail(ns).max() - ind["low"].tail(ns).min()) / last["close"]
    rl = (ind["high"].tail(nl).max() - ind["low"].tail(nl).min()) / last["close"]
    trig = float(ind["high"].tail(int(v["trigger_lookback_sessions"])).max())
    out.append({"setup": "tight base / VCP",
                "trigger": f"base {rs:.1%} vs {rl:.1%} over {nl} sessions (needs < {float(v['max_short_range_pct']):.0%} "
                           f"and < {float(v['max_range_ratio']):.0%} of the long range); then a close above {trig:.2f}",
                "distance_pct": trig / last["close"] - 1})
    return sorted(out, key=lambda x: abs(x["distance_pct"]))


def _own_history(store, sym: str) -> dict:
    from swing.backtest.runner import list_runs, load_run

    runs = list_runs(store)
    if not runs:
        return {}
    p = f"{load_run(store, runs[0]['run_id'])['path']}/signal_study.parquet"
    try:
        st = pd.read_parquet(p)
    except FileNotFoundError:
        return {}
    st = st[st["symbol"] == sym]
    return {k: {"signals": int(len(g)), "hit_rate": float(g["label"].mean()), "mean_r_net": float(g["r_net"].mean()),
                "last": [str(pd.Timestamp(x).date()) for x in g["date"].tail(5)]}
            for k, g in st.groupby("setup")}


def _score_setups(ctx, d: date, sym: str, setups: list, champion, not_member: bool) -> Optional[str]:
    """Attach the champion's probability, EV and SHAP drivers to each active setup (in place)."""
    if champion is None:
        return None
    if not_member:
        for s in setups:
            s["probability_note"] = "not scored: the model was trained on index members only"
        return None
    from swing.models.scoring import score_signals
    from swing.pipeline.daily import _scan_frame

    frame = _scan_frame(ctx, d)
    frame = frame[frame["symbol"] == sym].reset_index(drop=True)
    sc = score_signals(ctx.store, ctx.cfg, frame) if len(frame) else None
    if sc is None:
        return None
    by_setup = {se: i for i, se in enumerate(frame["setup"])}
    for s in setups:
        i = by_setup.get(s["setup"])
        if i is not None:
            s["probability"], s["ev_pct"], s["drivers"] = float(sc["p"][i]), float(sc["ev_pct"][i]), sc["drivers"][i]
            s["probability_note"] = (f"p(target before stop) {s['probability']:.0%} from model {sc['model_version']} "
                                     f"trained through {sc['trained_through']}")
    return sc["model_version"]


def analyze(ctx, raw_symbol: str, on: Optional[date] = None) -> dict:
    from swing.models.registry import load_model
    from swing.pipeline.momentum_live import price_panels
    from swing.momentum.strategy import momentum_scores
    from swing.pipeline.status import upcoming_events
    from swing.tracking.predictions import log_predictions

    cfg, store = ctx.cfg, ctx.store
    cal = TradingCalendar.from_store(store, cfg)
    d = on or cal.latest_completed_session(ctx.clock())
    if not cal.is_trading_day(d):
        d = cal.previous_session(d)
    sym, notes = resolve_symbol(store, cfg, raw_symbol, d)
    frame, origin = _frame(store, cfg, sym)
    warnings = []
    if frame is None:
        raise SymbolNotFound(sym, [])
    frame = frame[pd.to_datetime(frame["date"]) <= pd.Timestamp(d)]          # nothing after the analysis date
    if frame.empty:
        raise SymbolNotFound(sym, [])
    last_bar = pd.Timestamp(frame["date"].iloc[-1]).date()
    if last_bar < d:
        warnings.append(f"no bar on {d}; latest data is {last_bar}")
        d = last_bar
    if origin == "built_from_bhavcopy":
        warnings.append("outside the tracked universe: built from NSE bhavcopy; the backtests never covered this stock")
    bench = store.read_index(cfg["indicators"]["rs_benchmark"])
    bench = bench[pd.to_datetime(bench["date"]) <= pd.Timestamp(d)]
    year_ago = pd.to_datetime(frame["date"]).iloc[max(len(frame) - int(cfg["indicators"]["high_low_sessions"]), 0)]
    canon = make_canonicalizer(store.query("SELECT old_symbol, new_symbol, change_date FROM symbol_changes"))
    past = store.query("SELECT symbol, ex_date, kind FROM corporate_actions WHERE kind IN ('demerger', 'arrangement') "
                       "AND ex_date > ? AND ex_date <= ?", (str(year_ago.date()), str(d)))
    for r in past.itertuples(index=False):
        if canon(r.symbol, d) == sym:
            warnings.append(f"{r.kind} on {r.ex_date} is not price-adjusted: 52-week, moving-average and "
                            "trend-filter figures spanning it are distorted")
    ind, sig = symbol_history(frame, bench, cfg)
    last = ind.iloc[-1]
    if len(ind) < int(cfg["indicators"]["high_low_sessions"]):
        warnings.append(f"only {len(ind)} sessions of history: 52-week and 200-day indicators are incomplete")
    trend = explain(last, last, cfg)
    membership = store.query("SELECT * FROM universe_membership")
    meta = store.query("SELECT symbol, company_name, industry FROM symbols")
    members = universe_on(membership, meta, d, cfg)
    row = members[members["symbol"] == sym]
    if row.empty:
        warnings.append("not a Nifty 500 member on this date: the setups were only tested on members")
    if last["avg_turnover_cr"] < float(cfg["trend_filter"]["min_avg_turnover_cr"]):
        warnings.append(f"average turnover Rs {last['avg_turnover_cr']:.1f} cr is below the Rs "
                        f"{float(cfg['trend_filter']['min_avg_turnover_cr']):g} cr floor")
    champion = load_model(store)
    model_note = ("no accepted model (Phase 5 verdict): probabilities are not shown" if champion is None
                  else f"model {champion[1]['version']} trained through {champion[1].get('trained_through')}")
    if champion is None:
        warnings.append(model_note)

    active = sig[pd.to_datetime(sig["date"]) == pd.Timestamp(d)] if not sig.empty else sig
    ev = upcoming_events(store, [sym], d, cal, 60)[sym]
    ban = any("F&O ban" in e for e in ev)
    res_known = [e for e in ev if e.startswith("results on")]
    setups = []
    if len(active):
        a = stops_and_targets(active, cfg)
        capital = float(cfg["pipeline"]["account_capital"])
        for r in a.itertuples(index=False):
            risk_ps = r.entry_ref - r.stop
            qty = int(min(float(cfg["portfolio"]["risk_per_trade"]) * capital // risk_ps,
                          float(cfg["portfolio"]["max_position_frac"]) * capital // r.entry_ref)) if risk_ps > 0 else 0
            setups.append({"setup": r.setup, "passes_trend_filter": bool(r.trend_pass), "entry_ref": r.entry_ref,
                           "trigger_level": r.level, "stop": r.stop, "stop_atr": r.stop_atr,
                           "stop_structure": r.stop_structure, "target": r.target, "risk_pct": r.risk_pct,
                           "reward_pct": r.reward_pct, "rr": r.reward_pct / r.risk_pct if r.risk_pct else None,
                           "risk_ok": bool(r.risk_ok), "qty": qty, "probability": None, "probability_note": model_note,
                           "features": r.features})
        version = _score_setups(ctx, d, sym, setups, champion, row.empty)
        log_predictions(store, "analyze", [{"signal_date": d, "symbol": sym, "setup": s["setup"],
                                            "p_win": s["probability"], "entry_ref": s["entry_ref"], "stop": s["stop"],
                                            "target": s["target"]} for s in setups],
                        version, int(cfg["risk"]["time_stop_sessions"]))
    mom_rank = None
    if not row.empty:
        closes, turn = price_panels(store, list(members["symbol"]), d, int(cfg["momentum"]["min_history_sessions"]) + 30)
        sc = momentum_scores(closes, turn, set(members["symbol"]), pd.Timestamp(d), cfg)
        m = sc[sc["symbol"] == sym]
        mom_rank = {"rank": int(m["rank"].iloc[0]), "of": int(len(sc))} if len(m) else None
    return {
        "disclaimer": DISCLAIMER, "symbol": sym, "requested": raw_symbol, "as_of": str(d), "notes": notes,
        "company_name": None if row.empty else row["company_name"].iloc[0],
        "sector": None if row.empty else row["sector"].iloc[0], "cap_bucket": None if row.empty else row["cap_bucket"].iloc[0],
        "price": {"close": float(last["close"]), "raw_close": float(last["raw_close"]), "rsi": float(last["rsi"]),
                  "atr": float(last["atr"]), "avg_turnover_cr": float(last["avg_turnover_cr"]),
                  "pct_from_high52": float(last["pct_from_high52"]), "rs_m3": float(last["rs_m3"]),
                  "rs_m6": float(last["rs_m6"])},
        "trend_filter": {"pass": bool(last["trend_pass"]), "rules": trend},
        "active_setups": setups,
        "nearest_setups": [] if setups else _nearest(ind, cfg),
        "if_it_triggers": None if setups else "no setup is active; any figures above describe what would trigger one, "
                                              "not a live signal",
        "events": {"results_known": res_known, "fno_ban_today": ban, "upcoming": ev},
        "momentum_rank": mom_rank, "own_history": _own_history(store, sym), "model": model_note,
        "warnings": warnings, "tradingview": cfg["pipeline"]["tradingview_url"].format(symbol=sym),
    }


def text_report(a: dict) -> str:
    L = [f"{a['symbol']} ({a.get('company_name') or '-'}) as of {a['as_of']}   {a['tradingview']}"]
    L += [f"  note: {n}" for n in a["notes"]]
    p = a["price"]
    L.append(f"  close {p['close']:.2f}  RSI {p['rsi']:.0f}  ATR {p['atr']:.2f}  turnover Rs {p['avg_turnover_cr']:.1f} cr  "
             f"{p['pct_from_high52']:+.1%} from 52w high  RS 3m {p['rs_m3']:+.1%} 6m {p['rs_m6']:+.1%}")
    L.append(f"  trend filter: {'PASS' if a['trend_filter']['pass'] else 'FAIL'}")
    for k, r in a["trend_filter"]["rules"].items():
        L.append(f"    [{'x' if r['pass'] else ' '}] {k}: {r['detail']}")
    if a["active_setups"]:
        for s in a["active_setups"]:
            L.append(f"  ACTIVE {s['setup']}: entry ~{s['entry_ref']:.2f}  stop {s['stop']:.2f} ({s['risk_pct']:.1%})  "
                     f"target {s['target']:.2f} ({s['reward_pct']:.1%})  R:R {s['rr']:.1f}  qty {s['qty']}  "
                     f"trend filter {'pass' if s['passes_trend_filter'] else 'FAIL'}  | {s['probability_note']}")
            if s.get("drivers"):
                L.append("      drivers: " + ", ".join(f"{x['feature']} {x['shap']:+.3f}" for x in s["drivers"]))
    else:
        L.append("  no setup active today. Nearest (if it triggers):")
        for n in a["nearest_setups"]:
            L.append(f"    - {n['setup']}: {n['trigger']}")
    L.append(f"  events: {a['events']['upcoming'] or 'none known within 60 sessions'}")
    if a["momentum_rank"]:
        L.append(f"  momentum rank today: {a['momentum_rank']['rank']} of {a['momentum_rank']['of']}")
    for k, h in a["own_history"].items():
        L.append(f"  history {k}: {h['signals']} signals, target hit {h['hit_rate']:.0%}, mean net {h['mean_r_net']:+.2f}R")
    L += [f"  ! {w}" for w in a["warnings"]]
    return "\n".join(L)
