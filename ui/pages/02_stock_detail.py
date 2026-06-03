"""Stock Detail page."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
import pandas as pd

st.set_page_config(page_title="Stock Detail", layout="wide")

from ui.theme import *
from config.settings import Settings
from strategies.screener import MasterScreener
from ui.components.charts import (candlestick_with_indicators,
                                   strategy_radar_chart, fibonacci_levels_chart)
from ui.components.tables import format_fundamentals_table
from ui.components.sidebar import render_sidebar

inject_css()
settings = st.session_state.get("settings", Settings())
screener = st.session_state.get("screener", MasterScreener(settings))
render_sidebar(settings)

page_title("Stock Deep-Dive", "Full technical · fundamental · sentiment · pattern analysis")

# ── Symbol input bar ───────────────────────────────────────────────────────────
preselected = st.session_state.get("detail_symbol", "RELIANCE.NS")
c_in, c_btn = st.columns([5, 1])
with c_in:
    sym = st.text_input("", value=preselected,
                        placeholder="Enter NSE symbol — e.g. TCS.NS · HDFCBANK.NS · BAJFINANCE.NS",
                        label_visibility="collapsed").strip().upper()
with c_btn:
    go = st.button("Analyze →", type="primary", use_container_width=True)

if not sym.endswith(".NS") and not sym.endswith(".BO"):
    sym += ".NS"

if go:
    st.session_state["detail_symbol"] = sym
    with st.spinner(f"Fetching data for {sym}…"):
        data = screener.run_single_stock(sym)
    st.session_state["detail_data"] = data

data = st.session_state.get("detail_data")
if not data:
    empty_state("🔍", "Enter a symbol and click Analyze",
                "Try: RELIANCE.NS · TCS.NS · HDFCBANK.NS · BAJFINANCE.NS · INFY.NS")
    st.stop()

df   = data.get("ohlcv")
fund = data.get("fundamental")
pats = data.get("patterns", [])
news = data.get("news", [])
ss   = data.get("strategy_scores", {})
sent = data.get("sentiment_score", 0.0)
slbl = data.get("sentiment_label", "Neutral")
fii  = data.get("fii_dii_trend", "Neutral")

if df is None or df.empty:
    st.error(f"No data found for **{sym}**. Verify the symbol.")
    st.stop()

cur  = float(df["Close"].iloc[-1])
name = fund.name if fund else sym
atr  = float(df["atr"].iloc[-1]) if "atr" in df.columns else cur * 0.02
t1   = round(cur * (1 + settings.target1_pct), 2)
t2   = round(cur * (1 + settings.target2_pct), 2)
sl   = round(cur - settings.atr_stop_loss_multiplier * atr, 2)

# ── Stock header card ──────────────────────────────────────────────────────────
sent_c = GREEN if sent > 0.15 else (RED if sent < -0.15 else TEXT2)
fii_c  = GREEN if fii == "Positive" else (RED if fii == "Negative" else TEXT2)

st.markdown(f"""
<div style="background:{SURFACE}; border:1px solid {BORDER}; border-radius:10px;
            padding:1.2rem 1.4rem; margin-bottom:1.25rem">
    <div style="display:flex; justify-content:space-between; align-items:flex-start;
                flex-wrap:wrap; gap:1rem; margin-bottom:1rem">
        <div>
            <h1 style="margin:0; font-size:1.4rem; font-weight:800">{name}</h1>
            <div style="font-size:.75rem; color:{TEXT3}; margin-top:.2rem;
                        font-family:'JetBrains Mono',monospace">
                {sym}
                {'&nbsp;&nbsp;·&nbsp;&nbsp;' + fund.sector if fund else ''}
                {'&nbsp;·&nbsp;' + fund.industry if fund and fund.industry else ''}
            </div>
        </div>
        <div style="text-align:right">
            <div style="font-size:1.9rem; font-weight:800; color:{TEXT1};
                        font-family:'JetBrains Mono',monospace">₹{cur:,.2f}</div>
        </div>
    </div>
    <div style="display:grid; grid-template-columns:repeat(5,1fr); gap:.75rem;
                padding-top:.9rem; border-top:1px solid {BORDER2}">
        {(''.join(f'<div><div style="font-size:.62rem; font-weight:700; color:{TEXT3}; text-transform:uppercase; letter-spacing:.08em; margin-bottom:.25rem">{lbl}</div><div style="font-size:.88rem; font-weight:600; color:{col}">{val}</div></div>' for lbl,val,col in [
            ("Market Cap", f"₹{fund.market_cap:,.0f}Cr" if fund else "—", TEXT1),
            ("P/E", f"{fund.pe_ratio:.1f}×" if fund and fund.pe_ratio else "—", TEXT1),
            ("ROE", f"{fund.roe*100:.1f}%" if fund and fund.roe else "—", GREEN if fund and fund.roe and fund.roe > 0.15 else TEXT1),
            ("Sentiment", slbl, sent_c),
            ("FII/DII", fii, fii_c),
        ]))}
    </div>
</div>""", unsafe_allow_html=True)

# ── Trade setup bar ────────────────────────────────────────────────────────────
risk  = cur - sl
rr    = (t1 - cur) / risk if risk > 0 else 0
sl_p  = (sl - cur) / cur * 100

st.markdown(f"""
<div style="display:grid; grid-template-columns:1fr 1fr 1fr 1fr; gap:.65rem; margin-bottom:1.25rem">
    <div style="background:{SURFACE}; border:1px solid {BORDER}; border-left:3px solid {BRAND};
                border-radius:8px; padding:.85rem 1rem">
        <div style="font-size:.65rem; font-weight:700; color:{TEXT3}; text-transform:uppercase; letter-spacing:.08em; margin-bottom:.3rem">Buy / Entry</div>
        <div style="font-size:1.2rem; font-weight:700; color:{TEXT1}; font-family:'JetBrains Mono',monospace">₹{cur:,.2f}</div>
        <div style="font-size:.7rem; color:{TEXT2}; margin-top:.15rem">Current market price</div>
    </div>
    <div style="background:{SURFACE}; border:1px solid {BORDER}; border-left:3px solid {GREEN};
                border-radius:8px; padding:.85rem 1rem">
        <div style="font-size:.65rem; font-weight:700; color:{TEXT3}; text-transform:uppercase; letter-spacing:.08em; margin-bottom:.3rem">Target 1</div>
        <div style="font-size:1.2rem; font-weight:700; color:{GREEN}; font-family:'JetBrains Mono',monospace">₹{t1:,.2f}</div>
        <div style="font-size:.7rem; color:{GREEN}; margin-top:.15rem">+{settings.target1_pct*100:.1f}% · R/R {rr:.1f}:1</div>
    </div>
    <div style="background:{SURFACE}; border:1px solid {BORDER}; border-left:3px solid #86EFAC;
                border-radius:8px; padding:.85rem 1rem">
        <div style="font-size:.65rem; font-weight:700; color:{TEXT3}; text-transform:uppercase; letter-spacing:.08em; margin-bottom:.3rem">Target 2</div>
        <div style="font-size:1.2rem; font-weight:700; color:#86EFAC; font-family:'JetBrains Mono',monospace">₹{t2:,.2f}</div>
        <div style="font-size:.7rem; color:#86EFAC; margin-top:.15rem">+{settings.target2_pct*100:.1f}% extended target</div>
    </div>
    <div style="background:{SURFACE}; border:1px solid {BORDER}; border-left:3px solid {RED};
                border-radius:8px; padding:.85rem 1rem">
        <div style="font-size:.65rem; font-weight:700; color:{TEXT3}; text-transform:uppercase; letter-spacing:.08em; margin-bottom:.3rem">Stop Loss</div>
        <div style="font-size:1.2rem; font-weight:700; color:{RED}; font-family:'JetBrains Mono',monospace">₹{sl:,.2f}</div>
        <div style="font-size:.7rem; color:{RED}; margin-top:.15rem">{sl_p:.1f}% · {settings.atr_stop_loss_multiplier}× ATR below entry</div>
    </div>
</div>""", unsafe_allow_html=True)

# ── Chart + Patterns + Strategies in tabs ────────────────────────────────────
ctab, ptab, stab, ftab, ntab = st.tabs(
    ["📊  Chart", "🔲  Patterns", "⚖️  Strategies", "📋  Fundamentals", "📰  News"])

with ctab:
    p_opts = {"3M":63,"6M":126,"1Y":252,"2Y":504,"5Y":1260}
    period = st.radio("", list(p_opts.keys()), index=2, horizontal=True,
                      label_visibility="collapsed")
    st.plotly_chart(
        candlestick_with_indicators(df.tail(p_opts[period]),
            title=f"{name} — {period}", patterns=pats,
            show_bb=True, show_sma=True, show_supertrend=True),
        use_container_width=True,
    )
    with st.expander("📐  Fibonacci Retracement Levels"):
        sh = float(df.tail(252)["High"].max())
        sl_ = float(df.tail(252)["Low"].min())
        st.plotly_chart(fibonacci_levels_chart(df.tail(252), sh, sl_), use_container_width=True)

with ptab:
    if pats:
        for p in pats:
            conf = int(p.confidence * 100)
            bc   = GREEN if conf >= 70 else (AMBER if conf >= 50 else RED)
            c1, c2 = st.columns([3, 1])
            with c1:
                st.markdown(f"""
                <div style="background:{SURFACE}; border:1px solid {BORDER}; border-radius:8px;
                            padding:.9rem 1rem; margin-bottom:.6rem">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:.5rem">
                        <div style="font-size:.9rem; font-weight:700; color:{TEXT1}">{p.pattern_name}</div>
                        <div style="font-size:.75rem; font-weight:700; color:{bc}">{conf}% confidence</div>
                    </div>
                    <div style="background:{SURFACE2}; border-radius:99px; height:4px; margin-bottom:.6rem; overflow:hidden">
                        <div style="width:{conf}%; height:100%; background:{bc}; border-radius:99px"></div>
                    </div>
                    <div style="font-size:.78rem; color:{TEXT2}; margin-bottom:.4rem">{p.description}</div>
                    {f'<div style="font-size:.75rem; color:{BLUE}; font-family:JetBrains Mono,monospace">⚑ Breakout level: ₹{p.breakout_price:,.1f}</div>' if p.breakout_price > 0 else ''}
                </div>""", unsafe_allow_html=True)
    else:
        empty_state("🔲", "No patterns detected",
                    "No established chart patterns found in the current window. The stock may be mid-trend.")

with stab:
    if ss:
        c_rad, c_sig = st.columns([1, 1])
        with c_rad:
            st.plotly_chart(strategy_radar_chart({k: v["score"] for k,v in ss.items()}),
                            use_container_width=True)
        with c_sig:
            for sname, sinfo in ss.items():
                score = sinfo["score"]
                bc    = GREEN if score >= 70 else (AMBER if score >= 50 else RED)
                passed= sum(1 for v in sinfo.get("signals",{}).values() if v)
                total = len(sinfo.get("signals",{}))
                with st.expander(f"{sname}  ·  {score:.0f}/100  ({passed}/{total} signals)"):
                    for sig, ok in sinfo.get("signals",{}).items():
                        c = GREEN if ok else RED
                        st.markdown(
                            f'<div style="font-size:.8rem; color:{c}; padding:.18rem 0">'
                            f'{"✓" if ok else "✗"} &nbsp;{sig.replace("_"," ")}</div>',
                            unsafe_allow_html=True)
    else:
        empty_state("⚖️", "No strategy signals",
                    "This stock did not qualify under any strategy. It may not be in Stage 2.")

with ftab:
    if fund:
        fd = format_fundamentals_table(fund)
        mid = len(fd)//2
        c1, c2 = st.columns(2)
        with c1:
            st.dataframe(fd.iloc[:mid], use_container_width=True, hide_index=True)
        with c2:
            st.dataframe(fd.iloc[mid:], use_container_width=True, hide_index=True)
    else:
        empty_state("📋", "No fundamental data", "Fundamental data unavailable for this symbol.")

with ntab:
    sc = int((sent + 1) / 2 * 100)
    sc_c = GREEN if sent > 0.15 else (RED if sent < -0.15 else TEXT2)
    st.markdown(f"""
    <div style="background:{SURFACE}; border:1px solid {BORDER}; border-radius:8px;
                padding:.9rem 1.1rem; margin-bottom:1rem">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:.6rem">
            <div>
                <span style="font-size:.88rem; font-weight:600; color:{sc_c}">{slbl}</span>
                <span style="font-size:.75rem; color:{TEXT3}; margin-left:.75rem">
                    Score <span style="font-family:'JetBrains Mono',monospace; color:{sc_c}">{sent:+.3f}</span>
                </span>
            </div>
            <span style="font-size:.75rem; color:{fii_c}; font-weight:600">FII/DII: {fii}</span>
        </div>
        <div style="background:{SURFACE2}; border-radius:99px; height:5px; overflow:hidden">
            <div style="width:{sc}%; height:100%; background:{sc_c}; border-radius:99px"></div>
        </div>
    </div>""", unsafe_allow_html=True)

    if news:
        for item in news[:10]:
            s = item.sentiment_score or 0.0
            ic = ("🟢" if s > 0.15 else ("🔴" if s < -0.15 else "⚪"))
            sc2 = GREEN if s > 0.15 else (RED if s < -0.15 else TEXT3)
            with st.expander(f"{ic}  {item.title}  —  {item.published_at.strftime('%d %b %Y')}"):
                st.markdown(f'<div style="font-size:.82rem; color:{TEXT2}; line-height:1.55">'
                            f'{item.summary or "No summary available."}</div>',
                            unsafe_allow_html=True)
                st.markdown(f'<div style="font-size:.72rem; color:{TEXT3}; margin-top:.5rem">'
                            f'Sentiment: <span style="color:{sc2}; font-family:JetBrains Mono,monospace; font-weight:600">{s:+.3f}</span>'
                            f'{"&nbsp;&nbsp;<a href=" + chr(34) + item.url + chr(34) + " target=_blank style=color:" + BLUE + ";text-decoration:none>View →</a>" if item.url else ""}'
                            f'</div>', unsafe_allow_html=True)
    else:
        empty_state("📰", "No news found", "No recent news available for this symbol.")
