"""Market Overview page."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
import pandas as pd

st.set_page_config(page_title="Market Overview", layout="wide")

from ui.theme import *
from config.settings import Settings
from data.cache import CacheManager
from data.fetcher import DataFetcher
from data.nse_flows import NSEFlows
from data.nse_live import NSELiveFetcher
from analysis.technical import TechnicalAnalyzer
from ui.components.charts import candlestick_with_indicators, fii_dii_bar_chart
from ui.components.sidebar import render_sidebar

inject_css()
settings = st.session_state.get("settings", Settings())
render_sidebar(settings)

cache   = CacheManager(settings.cache_db_path)
fetcher = DataFetcher(settings, cache)
tech    = TechnicalAnalyzer(settings)
flows   = NSEFlows(cache, settings.cache_ttl_flows_hours)
live    = NSELiveFetcher()

page_title("Market Overview", "Nifty 50 stage · FII/DII institutional flows · Regime interpretation")

# ── Market status ──────────────────────────────────────────────────────────────
try:
    is_open = live.is_market_open()
except Exception:
    is_open = False

st.markdown(f"""
<div style="display:inline-flex; align-items:center; gap:.5rem; margin-bottom:1.25rem;
            background:{'rgba(63,185,80,.1)' if is_open else 'rgba(248,81,73,.08)'};
            border:1px solid {'rgba(63,185,80,.3)' if is_open else 'rgba(248,81,73,.25)'};
            border-radius:6px; padding:.35rem .85rem">
    <span style="width:7px; height:7px; border-radius:50%;
                 background:{'#3FB950' if is_open else '#F85149'};
                 {'animation:pulse 2s infinite' if is_open else ''}"></span>
    <span style="font-size:.8rem; font-weight:600; color:{'#3FB950' if is_open else '#F85149'}">
        NSE {'Market Open' if is_open else 'Market Closed'}
    </span>
</div>""", unsafe_allow_html=True)

# ── Nifty 50 data ──────────────────────────────────────────────────────────────
section("Nifty 50 Index")
with st.spinner("Loading Nifty 50…"):
    nraw = fetcher.fetch_benchmark()
    ndf  = tech.compute_all(nraw) if not nraw.empty else pd.DataFrame()

if not ndf.empty:
    cur_n  = float(ndf["Close"].iloc[-1])
    sma50  = float(ndf["sma50"].iloc[-1])  if "sma50"  in ndf.columns else None
    sma200 = float(ndf["sma200"].iloc[-1]) if "sma200" in ndf.columns else None
    rsi_v  = float(ndf["rsi"].iloc[-1])    if "rsi"    in ndf.columns else 50
    adx_v  = float(ndf["adx"].iloc[-1])    if "adx"    in ndf.columns else 0
    stage  = int(ndf["weinstein_stage"].iloc[-1]) if "weinstein_stage" in ndf.columns else 0

    vs200  = cur_n - sma200 if sma200 else 0
    stg_lb = {1:"Stage 1 — Accumulation",2:"Stage 2 — Markup ✓",3:"Stage 3 — Distribution",4:"Stage 4 — Decline"}
    stg_c  = {1:TEXT2, 2:GREEN, 3:AMBER, 4:RED}

    k_cols = st.columns(5)
    kpi(k_cols, [
        ("Nifty 50",    f"{cur_n:,.0f}",  "", TEXT1),
        ("vs SMA 200",  f"{vs200:+,.0f}",  f"₹{sma200:,.0f}" if sma200 else "", GREEN if vs200>0 else RED),
        ("RSI (14)",    f"{rsi_v:.1f}",   "Overbought" if rsi_v>70 else "Oversold" if rsi_v<40 else "Healthy",
                        RED if rsi_v>70 else GREEN if rsi_v<40 else GREEN),
        ("ADX",         f"{adx_v:.1f}",   "Strong trend" if adx_v>25 else "Weak trend", GREEN if adx_v>25 else TEXT2),
        ("Stage",       stg_lb.get(stage,"—"), "Weinstein analysis", stg_c.get(stage, TEXT2)),
    ])

    st.markdown("<div style='margin:.75rem 0'/>", unsafe_allow_html=True)
    p_opt = st.radio("", ["3M","6M","1Y","2Y"], index=2, horizontal=True, label_visibility="collapsed")
    p_map = {"3M":63,"6M":126,"1Y":252,"2Y":504}
    st.plotly_chart(candlestick_with_indicators(ndf.tail(p_map[p_opt]),
        title=f"Nifty 50 — {p_opt}", show_bb=True, show_sma=True),
        use_container_width=True)

# ── FII/DII ────────────────────────────────────────────────────────────────────
section("FII / DII Flows")
with st.spinner("Fetching institutional flows…"):
    fdf  = flows.get_recent_flows(days=20)
    ftrd = flows.get_flow_trend()

ft_c = GREEN if ftrd=="Positive" else RED if ftrd=="Negative" else TEXT2

st.markdown(f"""
<div style="display:inline-flex; align-items:center; gap:.5rem; margin-bottom:1rem;
            background:{GREEN_DIM if ftrd=='Positive' else RED_DIM if ftrd=='Negative' else SURFACE2};
            border:1px solid {ft_c}40; border-radius:6px; padding:.35rem .85rem">
    <span style="font-size:.85rem; font-weight:700; color:{ft_c}">
        {'↑' if ftrd=='Positive' else '↓' if ftrd=='Negative' else '→'}
    </span>
    <span style="font-size:.8rem; font-weight:600; color:{ft_c}">5-day FII+DII trend: {ftrd}</span>
</div>""", unsafe_allow_html=True)

if not fdf.empty:
    r5   = fdf.tail(5)
    nfii = r5["fii_net_buy"].sum()
    ndii = r5["dii_net_buy"].sum()
    c_f1, c_f2, c_f3 = st.columns([1, 1, 3])
    with c_f1:
        kpi([c_f1], [("FII Net (5d)", f"₹{nfii:+,.0f}Cr",
                      "Buying" if nfii>0 else "Selling", GREEN if nfii>0 else RED)])
    with c_f2:
        kpi([c_f2], [("DII Net (5d)", f"₹{ndii:+,.0f}Cr",
                      "Buying" if ndii>0 else "Selling", GREEN if ndii>0 else RED)])
    with c_f3:
        st.plotly_chart(fii_dii_bar_chart(fdf), use_container_width=True)
else:
    alert("FII/DII data unavailable — NSE API may be restricted outside trading hours.", "warning")

# ── Market interpretation ──────────────────────────────────────────────────────
section("Regime Interpretation")
if not ndf.empty:
    signals = []
    if stage==2:    signals.append((GREEN, "✓", "Nifty Stage 2 (Markup)", "Optimal for breakout buying — all screener tiers active"))
    elif stage==4:  signals.append((RED,   "✗", "Nifty Stage 4 (Decline)", "Avoid new positions — wait for Stage 2 return"))
    elif stage==3:  signals.append((AMBER, "!", "Nifty Stage 3 (Distribution)", "Caution — potential top forming, tighten stops"))
    else:           signals.append((TEXT2, "○", "Nifty Stage 1 (Accumulation)", "Base building — wait for Stage 2 breakout"))

    if rsi_v>70: signals.append((AMBER, "!", f"RSI {rsi_v:.0f} — Overbought", "Short-term pullback risk, avoid chasing breakouts"))
    elif rsi_v<40: signals.append((RED, "✗", f"RSI {rsi_v:.0f} — Oversold", "Market under stress, defensive positioning"))
    else: signals.append((GREEN, "✓", f"RSI {rsi_v:.0f} — Healthy", "Momentum in normal range, favourable for entries"))

    if adx_v>25: signals.append((GREEN, "✓", f"ADX {adx_v:.0f} — Strong Trend", "Trend-following strategies working well"))
    else: signals.append((TEXT2, "○", f"ADX {adx_v:.0f} — Weak Trend", "Range-bound market — be selective"))

    if ftrd=="Positive":   signals.append((GREEN, "✓", "FII+DII Buying", "Institutional support reinforces uptrend"))
    elif ftrd=="Negative": signals.append((RED,   "✗", "FII+DII Selling", "Institutional distribution — wait for reversal"))

    rows = "".join(f"""
    <div style="display:flex; gap:.85rem; align-items:flex-start; padding:.65rem 0;
                border-bottom:1px solid {BORDER2}">
        <div style="width:22px; height:22px; border-radius:5px; background:{c}1A;
                    display:flex; align-items:center; justify-content:center;
                    font-size:.78rem; font-weight:700; color:{c}; flex-shrink:0">{icon}</div>
        <div>
            <div style="font-size:.85rem; font-weight:600; color:{c}">{title}</div>
            <div style="font-size:.76rem; color:{TEXT2}; margin-top:.1rem">{detail}</div>
        </div>
    </div>""" for c,icon,title,detail in signals)

    st.markdown(f"""
    <div style="background:{SURFACE}; border:1px solid {BORDER}; border-radius:8px;
                padding:.75rem 1rem">
        {rows}
    </div>""", unsafe_allow_html=True)
