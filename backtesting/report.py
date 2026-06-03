"""Backtesting result formatting helpers."""
from __future__ import annotations

import pandas as pd

from backtesting.engine import BacktestResult


def format_metrics_table(result: BacktestResult) -> pd.DataFrame:
    """Return a display-ready DataFrame of key metrics."""
    m = result.metrics
    rows = [
        ("CAGR", f"{m.get('CAGR', 0):.1f}%"),
        ("Sharpe Ratio", f"{m.get('Sharpe', 0):.2f}"),
        ("Sortino Ratio", f"{m.get('Sortino', 0):.2f}"),
        ("Max Drawdown", f"{m.get('Max Drawdown', 0):.1f}%"),
        ("Calmar Ratio", f"{m.get('Calmar', 0):.2f}"),
        ("Win Rate (any profit)", f"{m.get('Win Rate', 0):.1f}%"),
        ("Target 1 Hit Rate (+17.5%)", f"{m.get('Target1 Hit Rate', 0):.1f}%"),
        ("Target 2 Hit Rate (+35%)", f"{m.get('Target2 Hit Rate', 0):.1f}%"),
        ("Profit Factor", f"{m.get('Profit Factor', 0):.2f}"),
        ("Total Trades", str(m.get("Total Trades", 0))),
        ("Avg Days Held", f"{m.get('Avg Days Held', 0):.0f} days"),
        ("Avg Return per Trade", f"{m.get('Avg Return %', 0):.1f}%"),
        ("Alpha vs Nifty", f"{m.get('Alpha', 0):.1f}%"),
        ("Beta", f"{m.get('Beta', 1):.2f}"),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def format_trades_table(result: BacktestResult, top_n: int = 20) -> pd.DataFrame:
    if result.trades.empty:
        return pd.DataFrame()
    trades = result.trades.copy()
    if "pnl" in trades.columns:
        trades = trades.sort_values("pnl", ascending=False)
    # Round numeric columns
    for col in ["entry_price", "exit_price", "pnl"]:
        if col in trades.columns:
            trades[col] = trades[col].round(2)
    return trades.head(top_n).reset_index(drop=True)
