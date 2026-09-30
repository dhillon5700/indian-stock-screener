"""Paper trading: the live strategies simulated from ``tracking.paper.start_date`` as if traded.

Both paper books are replays with the same engines the backtests use, fed only point-in-time
data, so each day's result is exactly what following the daily reports would have produced:

* ``momentum``: the live momentum variant (``momentum.live``), rebalanced monthly;
* ``swing_watchlist``: the watchlist traded under the headline backtest rules (next-open entries,
  ATR stop, 2R target, 20-session time stop, regime filter, portfolio caps, costs).

Results are compared with what the backtests led us to expect.
"""
from __future__ import annotations

from datetime import date
from typing import Optional

import pandas as pd

from swing import DISCLAIMER
from swing.backtest.data import build_backtest_data
from swing.backtest.engine import Backtester, Variant
from swing.backtest.metrics import equity_stats, trade_stats
from swing.common.config import Config
from swing.momentum.strategy import MomentumBacktest, price_matrices


def _summary(eq: pd.DataFrame, cfg: Config, cap: float, trades: pd.DataFrame) -> dict:
    if eq is None or eq.empty:
        return {"days": 0}
    es = equity_stats(eq, cfg, cap)
    return {"days": int(len(eq)), "final_equity": es.get("final_equity"), "total_return": es.get("total_return"),
            "max_drawdown": es.get("max_drawdown"), "trades": int(len(trades)) if trades is not None else 0,
            "equity": [{"date": str(r.date), "equity": float(r.equity)} for r in eq.itertuples(index=False)],
            "open_positions_today": int(eq["positions"].iloc[-1])}


def paper_trading(store, cfg: Config, end: Optional[date] = None) -> dict:
    pp = cfg["tracking"]["paper"]
    start = pd.Timestamp(pp["start_date"]).date()
    cap = float(pp["initial_capital"])
    data = build_backtest_data(store, cfg)
    end = end or data.sessions[-1]
    out = {"disclaimer": DISCLAIMER, "start_date": str(start), "as_of": str(end),
           "note": "Paper trading replays the live rules from the start date with point-in-time data; no orders are placed."}
    if end <= start:
        out["status"] = f"paper trading starts {start}; no sessions yet"
        out["books"] = {}
        return out
    cfg_cap = cfg.with_overrides({"portfolio.initial_capital": cap})
    m = store.query("SELECT symbol, start_date, end_date FROM universe_membership WHERE index_name = ?",
                    (cfg["universe"]["base_index"],))
    m["s"] = pd.to_datetime(m["start_date"])
    m["e"] = pd.to_datetime(m["end_date"]).fillna(pd.Timestamp("2100-01-01"))
    c, o, t = price_matrices(data)
    mom = MomentumBacktest(data, c, o, t, m, cfg_cap, True, start, end, overrides=cfg["momentum"]["live"].to_dict()).run()
    ev = cfg["backtest"]["exit_variants"][0]
    v = Variant(ev["name"], ev["target_r"], None, [], cfg["risk"]["default_stop_method"], True, tag="swing_watchlist")
    sw = Backtester(data, cfg_cap, v, apply_tax=True, start=start, end=end).run()
    out["books"] = {
        "momentum": _summary(mom["equity"], cfg, cap, mom["trades"]) | {
            "trades_list": mom["trades"].tail(50).assign(buy_date=lambda x: x["buy_date"].astype(str),
                                                         sell_date=lambda x: x["sell_date"].astype(str)).to_dict("records")
            if len(mom["trades"]) else []},
        "swing_watchlist": _summary(sw["equity"], cfg, cap, sw["trades"]) | {
            "trade_stats": trade_stats(sw["trades"]),
            "trades_list": sw["trades"].drop(columns="features", errors="ignore").tail(50).astype(
                {"entry_date": str, "exit_date": str, "signal_date": str}).to_dict("records") if len(sw["trades"]) else []},
    }
    out["status"] = "ok"
    return out
