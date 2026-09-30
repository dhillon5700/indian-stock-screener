"""Backtest metrics and benchmarks."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from swing.backtest.costs import CostModel, ltcg_tax
from swing.common.config import Config


def _longest_losing_streak(pnl: pd.Series) -> int:
    best = cur = 0
    for x in pnl:
        cur = cur + 1 if x <= 0 else 0
        best = max(best, cur)
    return best


def trade_stats(tr: pd.DataFrame) -> dict:
    if tr is None or tr.empty:
        return {"trades": 0}
    tr = tr.sort_values("exit_date")
    wins, losses = tr[tr["pnl"] > 0], tr[tr["pnl"] <= 0]
    gross_win, gross_loss = wins["pnl"].sum(), -losses["pnl"].sum()
    return {
        "trades": int(len(tr)),
        "win_rate": float(len(wins) / len(tr)),
        "avg_win_pct": float(wins["return_pct"].mean()) if len(wins) else 0.0,
        "avg_loss_pct": float(losses["return_pct"].mean()) if len(losses) else 0.0,
        "profit_factor": float(gross_win / gross_loss) if gross_loss > 0 else float("inf"),
        "expectancy_r": float(tr["r_multiple"].mean()),
        "expectancy_pct": float(tr["return_pct"].mean()),
        "avg_holding_sessions": float(tr["holding_sessions"].mean()),
        "longest_losing_streak": _longest_losing_streak(tr["pnl"]),
        "total_pnl": float(tr["pnl"].sum()),
        "total_charges": float(tr["charges"].sum()),
        "exit_reasons": {k: int(v) for k, v in tr["exit_reason"].value_counts().items()},
    }


def equity_stats(eq: pd.DataFrame, cfg: Config, capital: float) -> dict:
    if eq is None or eq.empty:
        return {}
    m = cfg["metrics"]
    s = eq.set_index(pd.to_datetime(eq["date"]))["equity"].astype(float)
    s = pd.concat([pd.Series([capital], index=[s.index[0] - pd.Timedelta(days=1)]), s])
    years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (s.iloc[-1] / capital) ** (1 / years) - 1 if years > 0 and s.iloc[-1] > 0 else float("nan")
    daily = s.pct_change().dropna()
    rf = float(m["risk_free_rate"]) / float(m["sessions_per_year"])
    ex = daily - rf
    ann = np.sqrt(float(m["sessions_per_year"]))
    flat = daily.std() < 1e-12                                # no exposure at all (e.g. regime filter all period)
    sharpe = float(ex.mean() / ex.std() * ann) if ex.std() > 0 and not flat else float("nan")
    downside = ex[ex < 0]
    sortino = (float(ex.mean() / downside.std() * ann)
               if len(downside) > 1 and downside.std() > 0 and not flat else float("nan"))
    dd = s / s.cummax() - 1
    me = s.iloc[1:].resample("ME").last()
    monthly = me.pct_change()
    monthly.iloc[0] = me.iloc[0] / capital - 1
    real = s.iloc[1:]                                       # without the prepended starting point
    yearly = real.resample("YE").last()
    yr = yearly.pct_change()
    yr.iloc[0] = yearly.iloc[0] / capital - 1
    return {
        "final_equity": float(s.iloc[-1]),
        "total_return": float(s.iloc[-1] / capital - 1),
        "cagr": float(cagr),
        "avg_monthly_return": float(monthly.mean()),
        "median_monthly_return": float(monthly.median()),
        "pct_positive_months": float((monthly > 0).mean()),
        "worst_month": float(monthly.min()),
        "best_month": float(monthly.max()),
        "max_drawdown": float(dd.min()),
        "sharpe": sharpe,
        "sortino": sortino,
        "monthly_returns": {k.strftime("%Y-%m"): float(v) for k, v in monthly.items()},
        "yearly_returns": {str(k.year): float(v) for k, v in yr.items()},
    }


def sanity_flags(ts: dict, es: dict, cfg: Config) -> list[str]:
    f = cfg["metrics"]["sanity_flags"]
    flags = []
    if ts.get("trades", 0) and ts["win_rate"] > float(f["max_win_rate"]):
        flags.append(f"win rate {ts['win_rate']:.0%} > {float(f['max_win_rate']):.0%}: check for leakage")
    if es and np.isfinite(es.get("sharpe", np.nan)) and es["sharpe"] > float(f["max_sharpe"]):
        flags.append(f"Sharpe {es['sharpe']:.2f} > {float(f['max_sharpe']):g}: check for leakage/overfitting")
    return flags


def benchmarks(regime: pd.DataFrame, start: date, end: date, cfg: Config) -> dict[str, pd.Series]:
    """Daily equity curves (starting capital) for Nifty 50 buy-and-hold and the fixed-CAGR fund.

    Buy-and-hold pays one round trip of charges and slippage; post-tax curves apply LTCG
    at the final date only.
    """
    cap = float(cfg["portfolio"]["initial_capital"])
    costs = CostModel.from_config(cfg)
    r = regime[(regime["date"] >= pd.Timestamp(start)) & (regime["date"] <= pd.Timestamp(end))].set_index("date")["close"]
    out: dict[str, pd.Series] = {}
    if len(r):
        slip = costs.slippage_per_side(1e9)
        buy_px = r.iloc[0] * (1 + slip)
        units = (cap - costs.buy_charges(cap)) / buy_px
        nifty = units * r
        exit_val = units * r.iloc[-1] * (1 - slip)
        final = exit_val - costs.sell_charges(exit_val)
        nifty.iloc[-1] = final
        out["nifty50_buy_hold"] = nifty
        post = nifty.copy()
        post.iloc[-1] = final - ltcg_tax(final - cap, cfg)
        out["nifty50_buy_hold_post_tax"] = post
        cagr = float(cfg["benchmarks"]["fixed_cagr_fund"]["cagr"])
        days = (r.index - r.index[0]).days
        fund = pd.Series(cap * (1 + cagr) ** (days / 365.25), index=r.index)
        out["fund_13pct"] = fund
        fpost = fund.copy()
        fpost.iloc[-1] = fund.iloc[-1] - ltcg_tax(fund.iloc[-1] - cap, cfg)
        out["fund_13pct_post_tax"] = fpost
    return out


def benchmark_stats(curves: dict[str, pd.Series], cfg: Config) -> dict[str, dict]:
    cap = float(cfg["portfolio"]["initial_capital"])
    res = {}
    for k, s in curves.items():
        eq = pd.DataFrame({"date": s.index, "equity": s.to_numpy()})
        e = equity_stats(eq, cfg, cap)
        res[k] = {x: e[x] for x in ("final_equity", "cagr", "max_drawdown", "sharpe", "avg_monthly_return",
                                    "pct_positive_months", "yearly_returns")}
    return res


def by_group(tr: pd.DataFrame, col: str) -> dict[str, dict]:
    if tr is None or tr.empty:
        return {}
    return {str(k): trade_stats(g) for k, g in tr.groupby(col)}
