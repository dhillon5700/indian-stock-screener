"""Home page."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

st.set_page_config(page_title="Indian Stock Screener",
                   page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

from ui.theme import *
from config.settings import Settings
from strategies.screener import MasterScreener

inject_css()

if "settings" not in st.session_state:
    st.session_state["settings"] = Settings()
if "screener" not in st.session_state:
    st.session_state["screener"] = MasterScreener(st.session_state["settings"])

# ── Page header ───────────────────────────────────────────────────────────────
st.markdown(f"""
<div style="margin-bottom:2rem">
    <div style="display:flex; align-items:center; gap:.75rem; margin-bottom:.5rem">
        <div style="width:42px; height:42px; background:{BRAND}; border-radius:10px;
                    display:flex; align-items:center; justify-content:center; flex-shrink:0">
            <span style="font-size:1.3rem">📈</span>
        </div>
        <h1 style="margin:0; font-size:1.6rem; font-weight:800; letter-spacing:-.03em">
            Indian Stock Screener
        </h1>
    </div>
    <p style="color:{TEXT2}; font-size:.9rem; margin:0; max-width:580px; line-height:1.5">
        6 legendary investment strategies · Nifty 50 → 500 · 5-year backtested win rates ·
        Real-time patterns and entry/exit levels
    </p>
    <div style="display:flex; gap:.5rem; flex-wrap:wrap; margin-top:.9rem">
        <span style="background:{BRAND_DIM}; color:#A78BFA; border:1px solid {BRAND}40;
              border-radius:5px; font-size:.72rem; font-weight:600; padding:.18rem .6rem">Weinstein Stage 2 Filter</span>
        <span style="background:{BRAND_DIM}; color:#A78BFA; border:1px solid {BRAND}40;
              border-radius:5px; font-size:.72rem; font-weight:600; padding:.18rem .6rem">Chart Pattern Detection</span>
        <span style="background:{BRAND_DIM}; color:#A78BFA; border:1px solid {BRAND}40;
              border-radius:5px; font-size:.72rem; font-weight:600; padding:.18rem .6rem">News Sentiment</span>
        <span style="background:{BRAND_DIM}; color:#A78BFA; border:1px solid {BRAND}40;
              border-radius:5px; font-size:.72rem; font-weight:600; padding:.18rem .6rem">FII/DII Flows</span>
    </div>
</div>
<hr style="border:none; border-top:1px solid {BORDER}; margin:0 0 2rem"/>
""", unsafe_allow_html=True)

# ── Strategy grid ─────────────────────────────────────────────────────────────
section("Investment Strategies")
strategies = [
    ("⚡", "SEPA", "Minervini", BRAND, "#7C3AED",
     "Full trend template: 50d > 150d > 200d MA aligned. RS at highs. VCP preferred entry.",
     "Trade Like a Stock Market Wizard"),
    ("📊", "CANSLIM", "William O'Neil", AMBER, "#D29922",
     "Earnings acceleration. Current EPS >25%, Annual EPS >25%, volume surge on breakout.",
     "How to Make Money in Stocks"),
    ("🌱", "GARP", "Peter Lynch", GREEN, "#3FB950",
     "Growth at reasonable price. PEG < 1.5, revenue growth >20%, ROE >15%, EPS consistency.",
     "One Up on Wall Street"),
    ("⚡", "Momentum", "Jesse Livermore", BLUE, "#58A6FF",
     "Price + volume trend following. Near 52w high, above all MAs, ADX >20, RVOL >1.5×.",
     "Reminiscences of a Stock Operator"),
    ("🏛️", "Value", "Graham", "#F87171", "#F87171",
     "30% margin of safety via Graham formula. Sector-relative PE, D/E < 0.5, consistent EPS.",
     "The Intelligent Investor"),
    ("🚀", "India Growth", "Jhunjhunwala/Kedia", "#A78BFA", "#A78BFA",
     "Mid-cap CAGR. Promoter >50%, revenue CAGR >20%, ₹1k–50k Cr market cap.",
     "Indian Market Wisdom"),
]

cols = st.columns(3)
for i, (icon, name, author, color, tc, desc, book) in enumerate(strategies):
    with cols[i % 3]:
        st.markdown(f"""
        <div style="background:{SURFACE}; border:1px solid {BORDER}; border-radius:8px;
                    padding:1rem 1.1rem; margin-bottom:.75rem">
            <div style="display:flex; align-items:center; gap:.55rem; margin-bottom:.6rem">
                <span style="font-size:1rem">{icon}</span>
                <span style="font-size:.9rem; font-weight:700; color:{tc}">{name}</span>
                <span style="margin-left:auto; font-size:.68rem; color:{TEXT3}">by {author}</span>
            </div>
            <p style="font-size:.78rem; color:{TEXT2}; line-height:1.55; margin:0 0 .6rem">{desc}</p>
            <div style="font-size:.68rem; color:{TEXT3}; border-top:1px solid {BORDER2};
                        padding-top:.5rem; margin-top:.5rem">📚 {book}</div>
        </div>""", unsafe_allow_html=True)

# ── Screener tiers ─────────────────────────────────────────────────────────────
section("4-Tier Screener — Win Rate by Conviction Level")
tiers = [
    ("🚀", "Momentum Breakout", "~35–40%", AMBER, "Nifty 50",
     "SEPA + CANSLIM + Momentum", "Stage 2 · RVOL >1.5× · ADX >18 · Green candle"),
    ("📈", "Bull Market Regime", "~42–48%", "#E09217", "Nifty 100",
     "SEPA + CANSLIM + Momentum", "All above + Nifty itself in Stage 2"),
    ("🎯", "Multi-Signal", "~50–55%", "#4CAF50", "Nifty 200",
     "All 6 strategies", "≥ 2 strategies agree · Composite ≥ 62"),
    ("💎", "High Conviction", "~55–65%", GREEN, "Nifty 500",
     "All 6 strategies", "≥ 3 agree · Pattern detected · Composite ≥ 70"),
]

t_cols = st.columns(4)
for col, (icon, name, wr, color, uni, strats, filt) in zip(t_cols, tiers):
    with col:
        st.markdown(f"""
        <div style="background:{SURFACE}; border:1px solid {BORDER}; border-radius:8px;
                    padding:1rem; text-align:center; margin-bottom:.75rem">
            <div style="font-size:1.3rem; margin-bottom:.4rem">{icon}</div>
            <div style="font-size:1.6rem; font-weight:800; color:{color};
                        font-family:'JetBrains Mono',monospace; line-height:1">{wr}</div>
            <div style="font-size:.8rem; font-weight:600; color:{TEXT1};
                        margin:.35rem 0 .7rem">{name}</div>
            <div style="font-size:.68rem; color:{TEXT3}; line-height:1.8;
                        border-top:1px solid {BORDER2}; padding-top:.65rem; text-align:left">
                🗂 {uni}<br>📐 {strats}<br>🔍 {filt}
            </div>
        </div>""", unsafe_allow_html=True)

# ── Quick start ────────────────────────────────────────────────────────────────
section("Quick Start")
c1, c2 = st.columns(2)
with c1:
    st.markdown(f"""
    <div style="background:{SURFACE}; border:1px solid {BORDER}; border-radius:8px; padding:1.1rem 1.2rem">
        <div style="font-size:.82rem; font-weight:600; color:{TEXT1}; margin-bottom:.75rem">Run your first scan</div>
        <div style="display:flex; flex-direction:column; gap:.55rem">
            {"".join(f'<div style="display:flex; gap:.7rem; align-items:flex-start"><span style="background:{BRAND}; color:white; border-radius:4px; font-size:.65rem; font-weight:700; padding:.1rem .4rem; flex-shrink:0; margin-top:.05rem">{n}</span><span style="font-size:.8rem; color:{TEXT2}">{t}</span></div>' for n,t in [
                ("1", "Open <strong style='color:" + TEXT1 + "'>Screener</strong> in the left sidebar"),
                ("2", "Select a tier tab — start with 🎯 Multi-Signal"),
                ("3", "Click <strong style='color:" + TEXT1 + "'>Run</strong> (~30s first load, cached after)"),
                ("4", "Select any result → click <strong style='color:" + TEXT1 + "'>Open Detail →</strong>"),
            ])}
        </div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""
    <div style="background:{SURFACE}; border:1px solid {BORDER}; border-radius:8px; padding:1.1rem 1.2rem">
        <div style="font-size:.82rem; font-weight:600; color:{TEXT1}; margin-bottom:.75rem">Pro tips</div>
        <div style="display:flex; flex-direction:column; gap:.55rem">
            {"".join(f'<div style="display:flex; gap:.6rem; align-items:flex-start"><span style="color:{BRAND}; font-size:.9rem; flex-shrink:0">›</span><span style="font-size:.8rem; color:{TEXT2}">{t}</span></div>' for t in [
                "Check <strong style='color:" + TEXT1 + "'>Market Overview</strong> first — only trade in Nifty Stage 2",
                "2nd run uses cache → completes in &lt;5 seconds",
                "Higher composite score = more strategies agreeing",
                "Use <strong style='color:" + TEXT1 + "'>Backtesting</strong> to validate before committing capital",
            ])}
        </div>
    </div>""", unsafe_allow_html=True)
