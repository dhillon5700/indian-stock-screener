"""Backtesting page."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
import pandas as pd
from datetime import datetime, timedelta

st.set_page_config(page_title="Backtesting", layout="wide")

from ui.theme import *
from config.settings import Settings
from config.stock_universe import get_symbols
from backtesting.engine import BacktestEngine
from backtesting.report import format_metrics_table, format_trades_table
from ui.components.charts import equity_curve_chart
from ui.components.sidebar import render_sidebar

inject_css()
settings = st.session_state.get("settings", Settings())
render_sidebar(settings)

page_title("Strategy Backtesting",
           "5-year simulation · Trailing stops · Breakeven mechanism · Nifty 50 benchmark")

# ── Configuration ──────────────────────────────────────────────────────────────
section("Configuration")
st.markdown(f'<div style="background:{SURFACE}; border:1px solid {BORDER}; border-radius:8px; padding:1.1rem 1.25rem; margin-bottom:.75rem">', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1:
    strat = st.selectbox("Strategy", ["SEPA","CANSLIM","Momentum","GARP","Value","India Growth"])
with c2:
    univ = st.selectbox("Universe",
        ["nifty50","nifty100","nifty200"], index=0,
        format_func=lambda x: {"nifty50":"Nifty 50","nifty100":"Nifty 100","nifty200":"Nifty 200"}[x])
with c3:
    start = st.date_input("From", pd.to_datetime("2019-01-01"))
with c4:
    end   = st.date_input("To",   datetime.now())

st.markdown("</div>", unsafe_allow_html=True)

c_cap, c_run = st.columns([3, 1])
with c_cap:
    capital = st.number_input("Initial Capital (₹)", min_value=100_000,
        max_value=100_000_000, value=1_000_000, step=100_000, format="%d")
with c_run:
    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("▶  Run Backtest", type="primary", use_container_width=True)

if run_btn:
    syms = get_symbols(univ, settings.market)[:50]
    eng  = BacktestEngine(settings)
    pb   = st.progress(0)
    sm   = st.empty()
    def _cb(msg, cur, total):
        pb.progress(int(cur/max(total,1)*100))
        sm.markdown(f'<div style="font-size:.75rem; color:{TEXT3}">{msg}</div>', unsafe_allow_html=True)
    with st.spinner("Running backtest…"):
        res = eng.backtest_strategy(strat, syms, str(start), str(end), float(capital), _cb)
    pb.empty(); sm.empty()
    st.session_state["bt_result"] = res

res = st.session_state.get("bt_result")
if res is None:
    empty_state("📉", "No backtest results",
                "Configure the parameters above and click Run Backtest to simulate the strategy.")
    st.stop()

if not res.metrics:
    st.error("No results produced. Try a wider date range.")
    st.stop()

m = res.metrics
final    = float(res.equity_curve.iloc[-1]) if not res.equity_curve.empty else capital
gain     = final - capital
cagr     = m.get("CAGR", 0)
maxdd    = m.get("Max Drawdown", 0)
sharpe   = m.get("Sharpe", 0)
alpha    = m.get("Alpha", 0)
wr       = m.get("Win Rate", 0)
t1h      = m.get("Target1 Hit Rate", 0)
trades_n = m.get("Total Trades", 0)

# ── Performance KPIs ──────────────────────────────────────────────────────────
section("Performance Summary")
k_cols = st.columns(5)
kpi(k_cols, [
    ("CAGR",           f"{cagr:.1f}%",   "annualised return",   GREEN if cagr>12 else AMBER if cagr>6 else RED),
    ("Max Drawdown",   f"{maxdd:.1f}%",  "peak to trough",      GREEN if maxdd>-15 else AMBER if maxdd>-25 else RED),
    ("Sharpe Ratio",   f"{sharpe:.2f}",  "risk-adjusted",       GREEN if sharpe>1 else AMBER if sharpe>0.5 else RED),
    ("Alpha vs Nifty", f"{alpha:+.1f}%", "annual outperformance",GREEN if alpha>0 else RED),
    ("Final Value",    f"₹{final:,.0f}", f"{gain/capital*100:+.1f}% total", GREEN if gain>=0 else RED),
])

# ── Win-rate highlight ─────────────────────────────────────────────────────────
section("Win Rate Analysis")
w_cols = st.columns(4)
kpi(w_cols, [
    ("Win Rate (any profit)", f"{wr:.1f}%",  "trades closed positive", GREEN if wr>=50 else AMBER if wr>=35 else RED),
    ("Target 1 Hit (+10%)",   f"{t1h:.1f}%", "reached T1 or better",   GREEN if t1h>=30 else AMBER),
    ("Total Trades",          str(trades_n), "executed over period",    TEXT2),
    ("Avg Days Held",         f"{m.get('Avg Days Held',0):.0f}",  "per trade", TEXT2),
])

# ── Equity curve ───────────────────────────────────────────────────────────────
section("Equity Curve vs Nifty 50")
if not res.equity_curve.empty:
    st.plotly_chart(equity_curve_chart(res.equity_curve, res.benchmark_equity,
                                        strat, float(capital)), use_container_width=True)

# ── Full metrics + trade log ───────────────────────────────────────────────────
c_m, c_t = st.columns([1, 1])
with c_m:
    section("All Metrics")
    st.dataframe(format_metrics_table(res), use_container_width=True, hide_index=True)
with c_t:
    section("Trade Log (Top 20 by P&L)")
    td = format_trades_table(res)
    if not td.empty:
        st.dataframe(td, use_container_width=True)
    else:
        alert("No trades executed in this period.", "warning")

st.markdown(f'<div style="font-size:.72rem; color:{TEXT3}; margin-top:.75rem">Symbols: {len(res.symbols_tested)} · Period: {res.start_date} → {res.end_date}</div>',
            unsafe_allow_html=True)
