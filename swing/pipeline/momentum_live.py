"""Live momentum portfolio (the pipeline's core strategy), using ``momentum.live`` settings.

Ranks use closes up to the report date. The strategy rebalances at the open of the first
session of each month, so the report produced after the *last* session of a month carries
the orders for the next open; on other days it shows the current target and your holdings.
Sizing follows the backtest: each position gets (capital x momentum_capital_frac) / hold_top_n,
so a half-invested (risk-off) book holds half the names and keeps the rest in cash.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from swing.common.config import Config
from swing.data.calendar import TradingCalendar
from swing.data.universe import universe_on
from swing.momentum.strategy import momentum_scores

CRORE = 1e7


def price_panels(store, symbols: list[str], d: date, sessions: int = 300) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(closes, 20-day avg turnover in Rs cr) date x symbol, up to ``d``."""
    closes, turn = {}, {}
    for s in symbols:
        f = store.read_stock(s)
        if f is None or f.empty:
            continue
        f = f[pd.to_datetime(f["date"]) <= pd.Timestamp(d)].tail(sessions)
        idx = pd.to_datetime(f["date"])
        closes[s] = pd.Series(f["close"].to_numpy(float), index=idx)
        turn[s] = pd.Series((f["close"] * f["volume"]).rolling(20, min_periods=20).mean().to_numpy() / CRORE, index=idx)
    c = pd.DataFrame(closes).sort_index()
    return c, pd.DataFrame(turn).reindex(c.index)


def live_momentum(store, cfg: Config, d: date, positions: pd.DataFrame, cal: TradingCalendar,
                  regime: dict) -> dict:
    mc, live = cfg["momentum"], cfg["momentum"]["live"]
    membership = store.query("SELECT * FROM universe_membership")
    meta = store.query("SELECT symbol, company_name, industry FROM symbols")
    members = universe_on(membership, meta, d, cfg)
    held = positions[positions["strategy"] == "momentum"] if len(positions) else positions
    syms = sorted(set(members["symbol"]) | set(held["symbol"] if len(held) else []))
    closes, turnover = price_panels(store, syms, d, int(mc["min_history_sessions"]) + 30)
    sc = momentum_scores(closes, turnover, set(members["symbol"]), pd.Timestamp(d), cfg, float(live["lowvol_weight"]))
    ranks = dict(zip(sc["symbol"], sc["rank"]))
    n_full = int(mc["hold_top_n"])
    risk_off = not regime["above_sma200"]
    n_target = {"half": n_full // 2, "cash": 0}.get(live["regime_mode"], n_full) if risk_off else n_full
    long_k = f"ret_m{int(max(mc['lookback_months']))}"
    pool = sc if not live["abs_momentum"] else sc[sc[long_k] > 0]
    capital = float(cfg["pipeline"]["account_capital"]) * float(cfg["pipeline"]["momentum_capital_frac"])
    per_name = capital / n_full
    last = closes.iloc[-1] if len(closes) else pd.Series(dtype=float)

    held_syms = list(held["symbol"]) if len(held) else []
    member_set = set(members["symbol"])
    sells, keep = [], []
    for s in held_syms:
        r = ranks.get(s)
        if s not in member_set:
            sells.append((s, "left the index"))
        elif r is None or r > int(mc["exit_rank_below"]):
            sells.append((s, f"rank {r or 'unranked'} below {int(mc['exit_rank_below'])}"))
        else:
            keep.append(s)
    if len(keep) > n_target:                                            # risk-off: keep the best-ranked only
        keep_sorted = sorted(keep, key=lambda s: ranks.get(s, 10 ** 9))
        for s in keep_sorted[n_target:]:
            sells.append((s, f"risk-off: holding only the top {n_target}"))
        keep = keep_sorted[:n_target]
    buys = []
    for r in pool.itertuples(index=False):
        if len(keep) + len(buys) >= n_target:
            break
        if r.symbol in keep or r.symbol in held_syms:
            continue
        px = float(last.get(r.symbol, np.nan))
        if np.isfinite(px) and px > 0:
            buys.append({"symbol": r.symbol, "rank": int(r.rank), "score": float(r.score), "last_close": px,
                         "qty": int(per_name // px), "value": float(int(per_name // px) * px)})
    nxt = cal.next_session(d)
    rebalance_next = nxt.month != d.month
    hold_rows = []
    for _, h in held.iterrows() if len(held) else []:
        px = float(last.get(h["symbol"], np.nan))
        status = next((why for s, why in sells if s == h["symbol"]), "keep")
        hold_rows.append({"symbol": h["symbol"], "qty": int(h["qty"]), "entry_price": float(h["entry_price"]),
                          "last_close": px, "pnl_pct": px / float(h["entry_price"]) - 1 if np.isfinite(px) else None,
                          "rank": ranks.get(h["symbol"]), "status": status})
    top = sc.head(n_full)[["symbol", "rank", "score"]].to_dict("records")
    return {"as_of": str(d), "next_session": str(nxt), "rebalance_at_next_open": bool(rebalance_next),
            "regime_mode": live["regime_mode"], "risk_off": bool(risk_off), "target_names": n_target,
            "capital": capital, "per_name_value": per_name, "ranked": int(len(sc)),
            "orders": {"sell": [{"symbol": s, "reason": why, "qty": int(held.loc[held["symbol"] == s, "qty"].iloc[0])}
                                for s, why in sells],
                       "buy": buys} if rebalance_next else None,
            "preview": None if rebalance_next else {"would_sell": [{"symbol": s, "reason": w} for s, w in sells],
                                                    "would_buy": [b["symbol"] for b in buys]},
            "holdings": hold_rows, "top": top}
