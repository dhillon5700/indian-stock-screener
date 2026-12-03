"""Event-driven daily portfolio simulation.

Order of events on each session ``t``:

1. **Open.** Positions whose open is at or below their stop exit at the open (gap through
   the stop); a fixed-target position whose open is at or above the target exits at the open.
   Then new entries fill at the open, from signals dated the previous session, after the
   entry rules (regime, results blackout, F&O ban, gap limits, stop distance, portfolio caps,
   monthly loss limit). Sizing uses equity at the previous close.
2. **Intraday** (the day's high/low; new positions included): if the stop and a profit level
   are both touched, the stop is assumed first (``risk.same_bar_stop_and_target``).
   Otherwise stop, then partial-profit levels, then the target.
3. **Close.** Time stop after ``risk.time_stop_sessions`` sessions (entry day = 1); trailing
   stops tighten from the close; positions are closed at the close before the ex-date of a
   corporate event that is not price-adjusted (demerger / arrangement / rights: such
   ex-dates are announced in advance, so this is implementable live); equity is marked to
   market; the monthly loss limit is checked.
4. **Financial-year end** (post-tax mode): STCG on the year's net realised gains is paid.

Fills include slippage; every leg pays the configured charges.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from swing.backtest.costs import CostModel, fiscal_year, stcg_tax
from swing.backtest.data import BacktestData
from swing.common.config import Config


@dataclass
class Variant:
    name: str
    target_r: Optional[float]
    trailing: Optional[dict]
    partials: list[dict]
    stop_method: str
    regime_filter: bool
    # optional overrides (pre-registered experiments); None = use config
    time_stop: Optional[int] = None
    atr_mult: Optional[float] = None
    min_turnover_cr: Optional[float] = None
    momentum_rank_max: Optional[int] = None
    tag: Optional[str] = None
    # ML selection: rank by expected value (signals need p_win / ev_pct), with thresholds
    rank_by: str = "priority"
    min_probability: Optional[float] = None
    min_ev_pct: Optional[float] = None
    top_n_per_day: Optional[int] = None

    @property
    def label(self) -> str:
        return self.tag or f"{self.name}|{self.stop_method}|regime_{'on' if self.regime_filter else 'off'}"


@dataclass
class Position:
    symbol: str
    setup: str
    sector: str
    signal_date: date
    entry_date: date
    entry_price: float
    qty0: int
    qty: int
    stop: float
    stop0: float
    risk_ps: float
    target: Optional[float]
    slip: float
    rs_rank: float
    regime: str
    features: dict
    held: int = 0
    trail_on: bool = False
    partials_done: set = field(default_factory=set)
    proceeds: float = 0.0
    charges: float = 0.0
    legs: list = field(default_factory=list)


def _bar(bars: dict, sym: str, d: pd.Timestamp):
    b = bars.get(sym)
    if b is None:
        return None
    try:
        return b.loc[d]
    except KeyError:
        return None


class Backtester:
    def __init__(self, data: BacktestData, cfg: Config, variant: Variant, apply_tax: bool,
                 start: Optional[date] = None, end: Optional[date] = None) -> None:
        self.d, self.cfg, self.v, self.apply_tax = data, cfg, variant, apply_tax
        self.costs = CostModel.from_config(cfg)
        bt, pf, rk = cfg["backtest"], cfg["portfolio"], cfg["risk"]
        self.start = start or pd.Timestamp(bt["start_date"]).date()
        self.end = end or (pd.Timestamp(bt["end_date"]).date() if bt["end_date"] else data.sessions[-1])
        self.capital = float(pf["initial_capital"])
        self.risk_frac = float(pf["risk_per_trade"])
        self.max_pos = int(pf["max_open_positions"])
        self.max_sector = int(pf["max_per_sector"])
        self.max_frac = float(pf["max_position_frac"])
        self.month_limit = float(pf["monthly_loss_limit"])
        self.atr_mult = float(variant.atr_mult if variant.atr_mult is not None else rk["atr_stop_multiple"])
        self.struct_buf = float(rk["structure_stop_buffer"])
        self.min_stop, self.max_stop = float(rk["min_stop_distance"]), float(rk["max_stop_distance"])
        self.time_stop = int(variant.time_stop if variant.time_stop is not None else rk["time_stop_sessions"])
        self.stop_first = rk["same_bar_stop_and_target"] == "stop"
        self.max_gap = float(bt["max_entry_gap_above_signal_close"])
        self.skip_below_stop = bool(bt["skip_if_open_below_stop"])
        prio = list(bt["same_day_signal_priority"])
        self.prio = {s: i for i, s in enumerate(prio)}
        ev = cfg["events"]
        self.events_on = bool(ev["enabled"])
        self.blackout = int(ev["results_blackout_sessions"])
        self.skip_ban = bool(ev["skip_fno_ban"])
        self.unknown_results_block = ev["unknown_results_date_policy"] == "block"
        rg = cfg["regime"]
        self.reg_long, self.reg_half = int(rg["no_new_longs_below_sma"]), int(rg["reduced_size_below_sma"])
        self.half_factor = float(rg["reduced_size_factor"])
        self.unknown_sector = cfg["universe"]["unknown_sector_label"]
        self.fy_month = int(cfg["tax"]["fy_start_month"])

    # ------------------------------------------------------------------ helpers
    def _sell(self, p: Position, qty: int, price: float, d: date, reason: str, dp_today: set) -> None:
        fill = price * (1 - p.slip)
        value = fill * qty
        ch = self.costs.sell_charges(value, charge_dp=(p.symbol, d) not in dp_today)
        dp_today.add((p.symbol, d))
        p.proceeds += value
        p.charges += ch
        p.qty -= qty
        p.legs.append({"date": d, "qty": qty, "price": fill, "reason": reason})
        self.cash += value - ch

    def _close_trade(self, p: Position, d: date) -> dict:
        cost = p.entry_price * p.qty0
        pnl = p.proceeds - cost - p.charges
        exit_value_px = p.proceeds / p.qty0
        rec = {
            "symbol": p.symbol, "setup": p.setup, "sector": p.sector, "signal_date": p.signal_date,
            "entry_date": p.entry_date, "exit_date": d, "entry_price": p.entry_price, "exit_price": exit_value_px,
            "qty": p.qty0, "stop_initial": p.stop0, "target": p.target, "risk_per_share": p.risk_ps,
            "pnl": pnl, "charges": p.charges, "return_pct": pnl / cost, "r_multiple": pnl / (p.risk_ps * p.qty0),
            "holding_sessions": p.held, "exit_reason": p.legs[-1]["reason"],
            "exit_reasons": "+".join(dict.fromkeys(l["reason"] for l in p.legs)),
            "rs_rank": p.rs_rank, "regime": p.regime, "features": p.features,
        }
        self.realised_fy[fiscal_year(d, self.fy_month)] = self.realised_fy.get(fiscal_year(d, self.fy_month), 0.0) + pnl
        return rec

    def _regime(self, sig_day: pd.Timestamp) -> str:
        r = self.regime_idx.get(sig_day)
        if r is None:
            return "unknown"
        close, s_long, s_half = r
        if not np.isfinite(s_long):
            return "unknown"
        if close < s_long:
            return "below_long"
        if np.isfinite(s_half) and close < s_half:
            return "below_half"
        return "ok"

    # ------------------------------------------------------------------ run
    def run(self) -> dict:
        d = self.d
        reg = d.regime
        self.regime_idx = {t: (c, a, b) for t, c, a, b in zip(
            reg["date"], reg["close"], reg[f"sma{self.reg_long}"], reg[f"sma{self.reg_half}"])}
        sessions = [s for s in d.sessions if self.start <= s <= self.end]
        sig = d.signals[(pd.to_datetime(d.signals["date"]) >= pd.Timestamp(self.start) - pd.Timedelta(days=10))]
        sig_by_day = {k: g for k, g in sig.groupby(pd.to_datetime(sig["date"]))}
        self.cash = self.capital
        self.realised_fy: dict[int, float] = {}
        positions: dict[str, Position] = {}
        trades, equity_rows, skips = [], [], {}
        tax_paid_total = 0.0
        prev_equity = self.capital
        month_start_equity, month_key, blocked = self.capital, None, False
        prev_session: Optional[date] = None
        cur_fy = fiscal_year(sessions[0], self.fy_month) if sessions else None

        def skip(reason: str) -> None:
            skips[reason] = skips.get(reason, 0) + 1

        for k, day in enumerate(sessions):
            t = pd.Timestamp(day)
            dp_today: set = set()
            # financial-year roll: pay last year's STCG
            fy = fiscal_year(day, self.fy_month)
            if fy != cur_fy:
                tax = stcg_tax(self.realised_fy.get(cur_fy, 0.0), self.cfg)
                if self.apply_tax and tax > 0:
                    self.cash -= tax
                    tax_paid_total += tax
                cur_fy = fy
            if (day.year, day.month) != month_key:
                month_key, month_start_equity, blocked = (day.year, day.month), prev_equity, False

            # 1a. gap exits at the open
            for sym in list(positions):
                p = positions[sym]
                b = _bar(d.bars, sym, t)
                if b is None:
                    continue
                if b["open"] <= p.stop:
                    self._sell(p, p.qty, b["open"], day, "gap_stop", dp_today)
                elif p.target is not None and b["open"] >= p.target:
                    self._sell(p, p.qty, b["open"], day, "gap_target", dp_today)
                if p.qty == 0:
                    trades.append(self._close_trade(p, day))
                    del positions[sym]

            # 1b. entries at the open from yesterday's signals
            if prev_session is not None:
                cands = sig_by_day.get(pd.Timestamp(prev_session))
                if cands is not None and len(cands) and self.v.rank_by == "ev":
                    ok = cands["p_win"].notna()
                    if self.v.min_probability is not None:
                        ok &= cands["p_win"] >= self.v.min_probability
                    if self.v.min_ev_pct is not None:
                        ok &= cands["ev_pct"] >= self.v.min_ev_pct
                    skips["below_ml_thresholds"] = skips.get("below_ml_thresholds", 0) + int((~ok).sum())
                    cands = cands[ok].sort_values("ev_pct", ascending=False)
                    if self.v.top_n_per_day is not None:
                        cands = cands.head(self.v.top_n_per_day)
                elif cands is not None and len(cands):
                    cands = cands.assign(_p=cands["setup"].map(self.prio).fillna(99)).sort_values(
                        ["_p", "rs_rank"], ascending=[True, False])
                if cands is not None and len(cands):
                    regime = self._regime(pd.Timestamp(prev_session))
                    for c in cands.itertuples(index=False):
                        if c.symbol in positions:
                            skip("already_held"); continue
                        if len(positions) >= self.max_pos:
                            skip("max_positions"); continue
                        if blocked:
                            skip("monthly_loss_limit"); continue
                        if self.v.min_turnover_cr is not None and not (c.avg_turnover_cr >= self.v.min_turnover_cr):
                            skip("below_variant_turnover_floor"); continue
                        if self.v.momentum_rank_max is not None:
                            mr = getattr(c, "mom_rank", float("nan"))
                            if not (mr <= self.v.momentum_rank_max):
                                skip("outside_momentum_top"); continue
                        size_mult = 1.0
                        if self.v.regime_filter:
                            if regime in ("below_long", "unknown"):
                                skip("regime_below_sma200"); continue
                            if regime == "below_half":
                                size_mult = self.half_factor
                        if self.events_on:
                            if self.skip_ban and bool(c.fno_ban):
                                skip("fno_ban"); continue
                            str_ = c.sessions_to_results
                            if (isinstance(str_, float) and math.isnan(str_)):
                                if self.unknown_results_block:
                                    skip("results_date_unknown"); continue
                            elif str_ <= self.blackout:
                                skip("results_blackout"); continue
                            if day in d.events.get(c.symbol, ()):
                                skip("event_on_entry_day"); continue
                        sector = c.sector if c.sector != self.unknown_sector else f"_unknown_{c.symbol}"
                        if sum(1 for p in positions.values() if p.sector == sector) >= self.max_sector:
                            skip("max_per_sector"); continue
                        b = _bar(d.bars, c.symbol, t)
                        if b is None or not np.isfinite(b["open"]):
                            skip("no_bar_on_entry_day"); continue
                        if b["open"] > c.close * (1 + self.max_gap):
                            skip("gap_up_too_far"); continue
                        slip = self.costs.slippage_per_side(b["avg_turnover_cr"])
                        entry = b["open"] * (1 + slip)
                        if self.v.stop_method == "atr":
                            stop = entry - self.atr_mult * c.atr
                        else:
                            stop = c.structure_stop * (1 - self.struct_buf)
                        if self.skip_below_stop and b["open"] <= stop:
                            skip("open_below_stop"); continue
                        risk_ps = entry - stop
                        if not (self.min_stop <= risk_ps / entry <= self.max_stop):
                            skip("stop_distance_out_of_bounds"); continue
                        risk_amt = self.risk_frac * prev_equity * size_mult
                        qty = int(risk_amt // risk_ps)
                        qty = min(qty, int(self.max_frac * prev_equity // entry))
                        while qty > 0 and qty * entry + self.costs.buy_charges(qty * entry) > self.cash:
                            qty = int(qty * 0.95) if qty > 20 else qty - 1
                        if qty <= 0:
                            skip("insufficient_cash_or_size"); continue
                        value = qty * entry
                        ch = self.costs.buy_charges(value)
                        self.cash -= value + ch
                        target = entry + self.v.target_r * risk_ps if self.v.target_r else None
                        positions[c.symbol] = Position(
                            c.symbol, c.setup, sector, prev_session, day, entry, qty, qty, stop, stop, risk_ps,
                            target, slip, float(c.rs_rank) if pd.notna(c.rs_rank) else float("nan"), regime,
                            c.features, charges=ch)

            # 2. intraday
            for sym in list(positions):
                p = positions[sym]
                b = _bar(d.bars, sym, t)
                if b is None:
                    continue
                levels = [(float(x["at_r"]), float(x["fraction"]), bool(x["move_stop_to_breakeven"]))
                          for x in self.v.partials if float(x["at_r"]) not in p.partials_done]
                next_profit = min([p.entry_price + r * p.risk_ps for r, _, _ in levels] +
                                  ([p.target] if p.target is not None else []), default=None)
                hit_stop = b["low"] <= p.stop
                hit_profit = next_profit is not None and b["high"] >= next_profit
                if hit_stop and (not hit_profit or self.stop_first):
                    self._sell(p, p.qty, p.stop, day, "stop" if p.stop < p.entry_price else "trail_stop", dp_today)
                else:
                    for r, frac, be in levels:
                        lvl = p.entry_price + r * p.risk_ps
                        if b["high"] >= lvl and p.qty > 0:
                            q = min(p.qty, max(1, int(round(frac * p.qty0))))
                            self._sell(p, q, lvl, day, f"partial_{r:g}R", dp_today)
                            p.partials_done.add(r)
                            if be:
                                p.stop = max(p.stop, p.entry_price)
                    if p.qty > 0 and p.target is not None and b["high"] >= p.target:
                        self._sell(p, p.qty, p.target, day, "target", dp_today)
                if p.qty == 0:
                    trades.append(self._close_trade(p, day))
                    del positions[sym]

            # 3. close
            nxt = sessions[k + 1] if k + 1 < len(sessions) else None
            mtm = 0.0
            for sym in list(positions):
                p = positions[sym]
                b = _bar(d.bars, sym, t)
                close = None if b is None else b["close"]
                p.held += 1 if b is not None else 0
                if close is not None:
                    tr = self.v.trailing
                    if tr:
                        if not p.trail_on and close >= p.entry_price + float(tr["activate_at_r"]) * p.risk_ps:
                            p.trail_on = True
                        if p.trail_on:
                            p.stop = max(p.stop, close - float(tr["multiple"]) * b["atr"])
                    if p.held >= self.time_stop:
                        self._sell(p, p.qty, close, day, "time_stop", dp_today)
                    elif nxt is not None and nxt in d.events.get(sym, ()):
                        self._sell(p, p.qty, close, day, "corporate_event_exit", dp_today)
                if p.qty == 0:
                    trades.append(self._close_trade(p, day))
                    del positions[sym]
                    continue
                last_close = close if close is not None else (p.legs[-1]["price"] if p.legs else p.entry_price)
                if close is None:
                    lb = d.bars.get(sym)
                    prior = lb.loc[:t]["close"] if lb is not None else pd.Series(dtype=float)
                    last_close = float(prior.iloc[-1]) if len(prior) else p.entry_price
                mtm += p.qty * last_close
            equity = self.cash + mtm
            if (equity - month_start_equity) / month_start_equity <= -self.month_limit:
                blocked = True
            equity_rows.append({"date": day, "equity": equity, "cash": self.cash, "positions": len(positions),
                                "tax_paid": tax_paid_total})
            prev_equity = equity
            prev_session = day

        # close anything still open at the last close
        if sessions:
            last = sessions[-1]
            dp_today = set()
            for sym in list(positions):
                p = positions[sym]
                lb = d.bars.get(sym)
                prior = lb.loc[:pd.Timestamp(last)]["close"] if lb is not None else pd.Series(dtype=float)
                self._sell(p, p.qty, float(prior.iloc[-1]) if len(prior) else p.entry_price, last, "end_of_test", dp_today)
                trades.append(self._close_trade(p, last))
            tax = stcg_tax(self.realised_fy.get(cur_fy, 0.0), self.cfg)
            if self.apply_tax and tax > 0:
                self.cash -= tax
                tax_paid_total += tax
            if equity_rows:
                equity_rows[-1].update({"equity": self.cash, "cash": self.cash, "positions": 0,
                                        "tax_paid": tax_paid_total})
        tr = pd.DataFrame(trades)
        eq = pd.DataFrame(equity_rows)
        return {"trades": tr, "equity": eq, "skips": skips, "tax_paid": tax_paid_total,
                "realised_by_fy": dict(sorted(self.realised_fy.items()))}
