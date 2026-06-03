"""Backtesting performance metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_cagr(equity_curve: pd.Series) -> float:
    """CAGR over the full equity curve period."""
    if len(equity_curve) < 2:
        return 0.0
    initial = float(equity_curve.iloc[0])
    final = float(equity_curve.iloc[-1])
    if initial <= 0:
        return 0.0
    years = len(equity_curve) / 252
    return (final / initial) ** (1 / years) - 1


def compute_sharpe(returns: pd.Series, risk_free_annual: float = 0.06) -> float:
    """Annualised Sharpe ratio. risk_free_annual = Indian 10yr G-sec ~6%."""
    if returns.std() == 0:
        return 0.0
    daily_rf = risk_free_annual / 252
    excess = returns - daily_rf
    return float(excess.mean() / excess.std() * np.sqrt(252))


def compute_max_drawdown(equity_curve: pd.Series) -> float:
    """Maximum peak-to-trough percentage decline."""
    roll_max = equity_curve.cummax()
    drawdown = (equity_curve - roll_max) / roll_max
    return float(drawdown.min())


def compute_win_rate(trades: pd.DataFrame) -> float:
    if trades.empty or "pnl" not in trades.columns:
        return 0.0
    return float((trades["pnl"] > 0).sum() / len(trades))


def compute_profit_factor(trades: pd.DataFrame) -> float:
    if trades.empty or "pnl" not in trades.columns:
        return 0.0
    gross_profit = trades.loc[trades["pnl"] > 0, "pnl"].sum()
    gross_loss = abs(trades.loc[trades["pnl"] < 0, "pnl"].sum())
    return float(gross_profit / gross_loss) if gross_loss > 0 else float("inf")


def compute_calmar(cagr: float, max_dd: float) -> float:
    return abs(cagr / max_dd) if max_dd != 0 else 0.0


def compute_sortino(returns: pd.Series, risk_free_annual: float = 0.06) -> float:
    daily_rf = risk_free_annual / 252
    excess = returns - daily_rf
    downside = excess[excess < 0].std()
    if downside == 0:
        return 0.0
    return float(excess.mean() / downside * np.sqrt(252))


def vs_benchmark(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> dict:
    """Alpha, Beta vs benchmark."""
    common = strategy_returns.index.intersection(benchmark_returns.index)
    if len(common) < 30:
        return {"alpha": 0.0, "beta": 1.0}
    s = strategy_returns.loc[common]
    b = benchmark_returns.loc[common]
    cov = np.cov(s, b)
    beta = cov[0, 1] / cov[1, 1] if cov[1, 1] != 0 else 1.0
    alpha = s.mean() * 252 - beta * b.mean() * 252
    return {"alpha": round(float(alpha), 4), "beta": round(float(beta), 4)}


def full_metrics(
    equity_curve: pd.Series,
    trades: pd.DataFrame,
    benchmark_equity: pd.Series,
) -> dict:
    returns = equity_curve.pct_change().dropna()
    bench_returns = benchmark_equity.pct_change().dropna()
    cagr = compute_cagr(equity_curve)
    max_dd = compute_max_drawdown(equity_curve)
    bm = vs_benchmark(returns, bench_returns)
    return {
        "CAGR": round(cagr * 100, 2),
        "Sharpe": round(compute_sharpe(returns), 2),
        "Sortino": round(compute_sortino(returns), 2),
        "Max Drawdown": round(max_dd * 100, 2),
        "Calmar": round(compute_calmar(cagr, max_dd), 2),
        "Win Rate": round(compute_win_rate(trades) * 100, 1),
        "Profit Factor": round(compute_profit_factor(trades), 2),
        "Total Trades": len(trades),
        "Alpha": round(bm["alpha"] * 100, 2),
        "Beta": bm["beta"],
    }
