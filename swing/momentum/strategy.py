"""Momentum benchmark (Phase 4).

Monthly rebalance on the first session of each month:

* **Ranking** uses closes up to the *previous* session (the last close of the prior month):
  for each point-in-time base-index member with enough history and turnover,
  ``score_k = return over k months, skipping the most recent month / annualised volatility``
  for k in ``momentum.lookback_months``; each is z-scored across that day's members and
  blended with ``lookback_weights``.
* **Portfolio**: hold the top ``hold_top_n``; a holding is sold when its rank falls below
  ``exit_rank_below`` or it leaves the index; free slots are filled from the top ranks.
  New positions get ``equity / hold_top_n``; existing ones are only resized when
  ``rebalance_existing_to_equal`` is true.
* Trades fill at the rebalance day's open (with slippage) and pay the same charges as the
  swing backtest. Positions are closed at the close before a demerger / arrangement /
  rights ex-date (not price-adjusted), and may be re-bought at the next rebalance.
* Tax per financial year: short-term (< ``ltcg_holding_days``) gains at the STCG rate,
  long-term gains at the LTCG rate above the yearly exemption; short-term losses also
  offset long-term gains.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from swing.backtest.costs import CostModel, fiscal_year
from swing.backtest.data import BacktestData
from swing.common.config import Config


def momentum_scores(closes: pd.DataFrame, turnover: pd.DataFrame, members: set[str], asof: pd.Timestamp,
                    cfg: Config, lowvol_weight: float = 0.0) -> pd.DataFrame:
    """Scores for ``members`` using data up to and including ``asof``. Higher = stronger.

    ``lowvol_weight`` > 0 blends in a low-volatility z-score: (1 - w) x momentum + w x (-z(vol)).
    Output also carries each lookback's raw return (``ret_m<k>``) for absolute-momentum filters.
    """
    m = cfg["momentum"]
    skip = int(m["skip_recent_months"]) * 21
    vol_n = int(m["volatility_sessions"])
    hist = closes.loc[:asof]
    cols = [s for s in members if s in hist.columns]
    hist = hist[cols]
    if len(hist) < int(m["min_history_sessions"]):
        return pd.DataFrame(columns=["symbol", "score", "rank"])
    valid = hist.iloc[-int(m["min_history_sessions"]):].notna().all()
    tv = turnover.loc[:asof, cols].iloc[-1]
    valid &= tv >= float(m["min_avg_turnover_cr"])
    vol = hist.pct_change(fill_method=None).iloc[-vol_n:].std() * np.sqrt(252)
    end = hist.iloc[-1 - skip]
    parts, rets = [], {}
    for k in m["lookback_months"]:
        n = int(k) * 21
        ret = end / hist.iloc[-1 - skip - n] - 1
        rets[f"ret_m{int(k)}"] = ret
        s = ret / vol
        s = s[valid & s.notna() & np.isfinite(s)]
        sd = s.std(ddof=0)
        z = (s - s.mean()) / sd if sd > 0 else s * 0.0          # a single stock (or no spread) scores 0
        parts.append(float(m["lookback_weights"][f"m{int(k)}"]) * z)
    score = sum(parts).dropna() if parts else pd.Series(dtype=float)
    if lowvol_weight and len(score):
        v = vol.reindex(score.index)
        vz = (v - v.mean()) / v.std(ddof=0) if v.std(ddof=0) > 0 else v * 0.0
        score = (1 - lowvol_weight) * score + lowvol_weight * (-vz)
    out = score.sort_values(ascending=False).to_frame("score")
    out["rank"] = np.arange(1, len(out) + 1)
    for k, r in rets.items():
        out[k] = r.reindex(out.index)
    return out.reset_index(names="symbol")


@dataclass
class Holding:
    qty: int
    cost: float          # per share incl. slippage
    buy_date: date
    slip: float


class MomentumBacktest:
    def __init__(self, data: BacktestData, closes: pd.DataFrame, opens: pd.DataFrame, turnover: pd.DataFrame,
                 membership: pd.DataFrame, cfg: Config, apply_tax: bool, start: Optional[date] = None,
                 end: Optional[date] = None, overrides: Optional[dict] = None) -> None:
        self.d, self.cfg, self.apply_tax = data, cfg, apply_tax
        self.closes, self.opens, self.turnover = closes, opens, turnover
        self.mem = membership
        m = cfg["momentum"]
        self.n, self.exit_rank = int(m["hold_top_n"]), int(m["exit_rank_below"])
        self.rebal_all = bool(m["rebalance_existing_to_equal"])
        self.exit_on_removal = bool(m["exit_on_index_removal"])
        self.start = start or pd.Timestamp(m["start_date"]).date()
        self.end = end or data.sessions[-1]
        self.costs = CostModel.from_config(cfg)
        t = cfg["tax"]
        self.fy_month = int(t["fy_start_month"])
        self.stcg, self.ltcg = float(t["stcg_rate"]), float(t["ltcg_rate"])
        self.lt_exempt, self.lt_days = float(t["ltcg_exemption_per_fy"]), int(t["ltcg_holding_days"])
        self.capital = float(cfg["portfolio"]["initial_capital"])
        ov = overrides or {}
        self.regime_mode = ov.get("regime_mode", "none")            # none | cash | half
        self.abs_momentum = bool(ov.get("abs_momentum", False))
        self.lowvol_weight = float(ov.get("lowvol_weight", 0.0))
        if "exit_rank_below" in ov:
            self.exit_rank = int(ov["exit_rank_below"])
        reg = data.regime.set_index("date")
        self._below200 = (reg["close"] < reg[f"sma{int(cfg['regime']['no_new_longs_below_sma'])}"])

    def _members(self, d: pd.Timestamp) -> set[str]:
        m = self.mem
        return set(m.loc[(m["s"] <= d) & (m["e"] > d), "symbol"])

    def _tax(self, fy: int) -> float:
        st, lt = self.gains.get(fy, (0.0, 0.0))
        if st < 0:
            lt += st
            st = 0.0
        return self.stcg * max(st, 0.0) + self.ltcg * max(lt - self.lt_exempt, 0.0)

    def _sell(self, sym: str, qty: int, px: float, day: date, reason: str, dp: set) -> None:
        h = self.hold[sym]
        fill = px * (1 - h.slip)
        value = fill * qty
        ch = self.costs.sell_charges(value, charge_dp=(sym, day) not in dp)
        dp.add((sym, day))
        self.cash += value - ch
        pnl = (fill - h.cost) * qty - ch
        fy = fiscal_year(day, self.fy_month)
        st, lt = self.gains.get(fy, (0.0, 0.0))
        if (day - h.buy_date).days > self.lt_days:
            lt += pnl
        else:
            st += pnl
        self.gains[fy] = (st, lt)
        self.trades.append({"symbol": sym, "buy_date": h.buy_date, "sell_date": day, "qty": qty, "buy_px": h.cost,
                            "sell_px": fill, "pnl": pnl, "charges": ch, "return_pct": fill / h.cost - 1,
                            "holding_days": (day - h.buy_date).days, "reason": reason})
        h.qty -= qty
        if h.qty == 0:
            del self.hold[sym]

    def _buy(self, sym: str, value: float, px: float, day: date) -> bool:
        slip = self.costs.slippage_per_side(self.turnover.at[pd.Timestamp(day), sym]
                                            if sym in self.turnover.columns else None)
        fill = px * (1 + slip)
        qty = int(value // fill)
        while qty > 0 and qty * fill + self.costs.buy_charges(qty * fill) > self.cash:
            qty -= max(1, qty // 50)
        if qty <= 0:
            return False
        self.cash -= qty * fill + self.costs.buy_charges(qty * fill)
        if sym in self.hold:
            h = self.hold[sym]
            h.cost = (h.cost * h.qty + fill * qty) / (h.qty + qty)
            h.qty += qty
        else:
            self.hold[sym] = Holding(qty, fill, day, slip)
        self.buys += 1
        return True

    def _open(self, t: pd.Timestamp, sym: str) -> float:
        return self.opens.at[t, sym] if sym in self.opens.columns else np.nan

    def _rebalance(self, day: date, asof: pd.Timestamp, dp: set, rank_log: list) -> None:
        """Rank with data up to ``asof`` (previous close); trade at ``day``'s open."""
        t = pd.Timestamp(day)
        members = self._members(asof)
        sc = momentum_scores(self.closes, self.turnover, members, asof, self.cfg, self.lowvol_weight)
        ranks = dict(zip(sc["symbol"], sc["rank"]))
        rank_log.append({"date": day, "ranked": len(sc)})
        risk_off = self.regime_mode != "none" and bool(self._below200.get(asof, False))
        n_target = 0 if (risk_off and self.regime_mode == "cash") else (
            self.n // 2 if (risk_off and self.regime_mode == "half") else self.n)
        for sym in list(self.hold):
            left = self.exit_on_removal and sym not in members
            weak = ranks.get(sym) is None or ranks[sym] > self.exit_rank
            px = self._open(t, sym)
            if (left or weak) and pd.notna(px):
                self._sell(sym, self.hold[sym].qty, px, day, "left_index" if left else "rank_below_exit", dp)
        if len(self.hold) > n_target:                                   # risk-off: keep only the best-ranked
            for sym in sorted(self.hold, key=lambda s: ranks.get(s, 10 ** 9))[n_target:]:
                px = self._open(t, sym)
                if pd.notna(px):
                    self._sell(sym, self.hold[sym].qty, px, day, "regime_reduce", dp)
        equity = self.cash + sum(h.qty * self.closes.at[asof, s] for s, h in self.hold.items()
                                 if pd.notna(self.closes.at[asof, s]))
        target_val = equity / self.n
        if self.rebal_all:
            for sym, h in list(self.hold.items()):
                px = self._open(t, sym)
                if pd.notna(px) and h.qty * px > target_val * 1.2:
                    self._sell(sym, int((h.qty * px - target_val) // px), px, day, "trim", dp)
        long_k = f"ret_m{int(max(self.cfg['momentum']['lookback_months']))}"
        for r in sc.itertuples(index=False):
            sym = r.symbol
            if len(self.hold) >= n_target:
                break
            if sym in self.hold or day in self.d.events.get(sym, ()):
                continue
            if self.abs_momentum and not (getattr(r, long_k) > 0):
                continue
            px = self._open(t, sym)
            if pd.notna(px):
                self._buy(sym, target_val, px, day)

    def run(self) -> dict:
        sessions = [s for s in self.d.sessions if self.start <= s <= self.end]
        self.cash, self.hold, self.gains, self.trades, self.buys = self.capital, {}, {}, [], 0
        eq_rows, rank_log = [], []
        cur_fy = fiscal_year(sessions[0], self.fy_month)
        tax_paid, prev, month = 0.0, None, None
        for k, day in enumerate(sessions):
            t = pd.Timestamp(day)
            dp: set = set()
            fy = fiscal_year(day, self.fy_month)
            if fy != cur_fy:
                tax = self._tax(cur_fy)
                if self.apply_tax and tax > 0:
                    self.cash -= tax
                    tax_paid += tax
                cur_fy = fy
            if prev is not None and (day.year, day.month) != month:     # first session of a month
                month = (day.year, day.month)
                self._rebalance(day, pd.Timestamp(prev), dp, rank_log)
            # forced exit before an unadjusted corporate event
            nxt = sessions[k + 1] if k + 1 < len(sessions) else None
            if nxt is not None:
                for sym in list(self.hold):
                    if nxt in self.d.events.get(sym, ()) and pd.notna(self.closes.at[t, sym]):
                        self._sell(sym, self.hold[sym].qty, self.closes.at[t, sym], day, "corporate_event_exit", dp)
            mtm = 0.0
            for sym, h in self.hold.items():
                px = self.closes.loc[:t, sym].dropna()
                mtm += h.qty * (px.iloc[-1] if len(px) else h.cost)
            eq_rows.append({"date": day, "equity": self.cash + mtm, "cash": self.cash, "positions": len(self.hold),
                            "tax_paid": tax_paid})
            prev = day
        last = pd.Timestamp(sessions[-1])
        dp = set()
        for sym in list(self.hold):
            px = self.closes.loc[:last, sym].dropna()
            self._sell(sym, self.hold[sym].qty, px.iloc[-1] if len(px) else self.hold[sym].cost, sessions[-1],
                       "end_of_test", dp)
        tax = self._tax(cur_fy)
        if self.apply_tax and tax > 0:
            self.cash -= tax
            tax_paid += tax
        eq_rows[-1].update({"equity": self.cash, "cash": self.cash, "positions": 0, "tax_paid": tax_paid})
        tr = pd.DataFrame(self.trades)
        eq = pd.DataFrame(eq_rows)
        return {"trades": tr, "equity": eq, "tax_paid": tax_paid, "buys": self.buys, "rebalances": len(rank_log),
                "gains_by_fy": {k: {"short_term": v[0], "long_term": v[1]} for k, v in sorted(self.gains.items())}}


def price_matrices(data: BacktestData) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(closes, opens, avg turnover) as date x symbol frames over all sessions."""
    idx = pd.to_datetime(data.sessions)
    closes = pd.DataFrame({s: b["close"] for s, b in data.bars.items()}).reindex(idx)
    opens = pd.DataFrame({s: b["open"] for s, b in data.bars.items()}).reindex(idx)
    turnover = pd.DataFrame({s: b["avg_turnover_cr"] for s, b in data.bars.items()}).reindex(idx)
    return closes, opens, turnover


def daily_momentum_ranks(closes: pd.DataFrame, turnover: pd.DataFrame, member: pd.DataFrame,
                         cfg: Config) -> pd.DataFrame:
    """Momentum rank of every member on every date (1 = strongest), vectorised.

    Row ``t`` uses data up to ``t`` only and equals ``momentum_scores(..., asof=t)`` ranks.
    ``member`` is a boolean date x symbol frame of point-in-time membership.
    """
    m = cfg["momentum"]
    skip = int(m["skip_recent_months"]) * 21
    vol_n = int(m["volatility_sessions"])
    min_hist = int(m["min_history_sessions"])
    vol = closes.pct_change(fill_method=None).rolling(vol_n, min_periods=vol_n).std() * np.sqrt(252)
    valid = (closes.notna().astype(int).rolling(min_hist, min_periods=min_hist).sum() == min_hist)
    valid &= turnover >= float(m["min_avg_turnover_cr"])
    valid &= member.reindex_like(closes).fillna(False).astype(bool)
    total = None
    for k in m["lookback_months"]:
        n = int(k) * 21
        s = (closes.shift(skip) / closes.shift(skip + n) - 1) / vol
        s = s.where(valid & np.isfinite(s))
        mu = s.mean(axis=1)
        sd = s.std(axis=1, ddof=0).replace(0, np.nan)
        z = s.sub(mu, axis=0).div(sd, axis=0).where(s.notna())
        z = z.where(~(s.notna() & sd.isna().to_numpy()[:, None]), 0.0)
        part = float(m["lookback_weights"][f"m{int(k)}"]) * z
        total = part if total is None else total + part
    return total.rank(axis=1, ascending=False, method="first")
