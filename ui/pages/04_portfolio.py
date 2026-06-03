"""Portfolio tracker page."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
import pandas as pd
from datetime import datetime

st.set_page_config(page_title="Portfolio", layout="wide")

from ui.theme import *
from config.settings import Settings
from data.cache import CacheManager
from data.fetcher import DataFetcher
from ui.components.sidebar import render_sidebar

inject_css()
settings = st.session_state.get("settings", Settings())
render_sidebar(settings)
cache   = CacheManager(settings.cache_db_path)
fetcher = DataFetcher(settings, cache)

page_title("Portfolio Tracker", "Track holdings with unrealised P&L")

# ── Add holding ─────────────────────────────────────────────────────────────────
section("Add Holding")
st.markdown(f'<div style="background:{SURFACE}; border:1px solid {BORDER}; border-radius:8px; padding:1rem 1.2rem">', unsafe_allow_html=True)
c1, c2, c3, c4, c5 = st.columns([2.5, 1, 1.5, 1.5, 1.2])
with c1: sym  = st.text_input("Symbol",     placeholder="RELIANCE.NS", label_visibility="visible").strip().upper()
with c2: qty  = st.number_input("Qty",       min_value=1, value=10)
with c3: bp   = st.number_input("Buy (₹)",   min_value=0.01, value=1000.0, format="%.2f")
with c4: bdate= st.date_input("Date",        value=datetime.now())
with c5:
    st.markdown("<br>", unsafe_allow_html=True)
    add = st.button("+ Add", type="primary", use_container_width=True)
st.markdown("</div>", unsafe_allow_html=True)

if add:
    if not sym:
        st.error("Enter a valid NSE symbol.")
    else:
        if not sym.endswith(".NS") and not sym.endswith(".BO"):
            sym += ".NS"
        port = st.session_state.get("portfolio", [])
        port.append({"Symbol":sym,"Qty":qty,"Buy Price":bp,"Buy Date":str(bdate)})
        st.session_state["portfolio"] = port
        st.success(f"Added {qty} × {sym} @ ₹{bp:,.2f}")

port = st.session_state.get("portfolio", [])
if not port:
    empty_state("💼", "Your portfolio is empty",
                "Add holdings above. Use the Screener to find stocks, then track them here.")
    st.stop()

# Actions
ca, cb, _ = st.columns([1.5, 1.5, 6])
with ca:
    refresh = st.button("⟳  Refresh Prices", use_container_width=True)
with cb:
    if st.button("🗑  Clear All", type="secondary", use_container_width=True):
        st.session_state["portfolio"] = []
        st.rerun()

if refresh:
    syms = list({p["Symbol"] for p in port})
    omap = fetcher.fetch_ohlcv_batch(syms, period="5d", force_refresh=True)
    st.session_state["live_prices"] = {
        s: float(df["Close"].iloc[-1]) if not df.empty else 0.0
        for s, df in omap.items()
    }

live = st.session_state.get("live_prices", {})

rows=[];t_inv=0.0;t_cur=0.0
for p in port:
    s=p["Symbol"]; q=p["Qty"]; b=p["Buy Price"]
    ltp = live.get(s, b)
    inv=q*b; cur=q*ltp; pnl=cur-inv; pp=pnl/inv*100 if inv else 0
    t_inv+=inv; t_cur+=cur
    rows.append({"Symbol":s,"Qty":q,"Buy Price":f"₹{b:,.2f}",
                 "LTP":f"₹{ltp:,.2f}" if ltp!=b else "—",
                 "Invested":f"₹{inv:,.0f}","Current":f"₹{cur:,.0f}",
                 "P&L":f"₹{pnl:+,.0f}","P&L %":f"{pp:+.1f}%","Date":p["Buy Date"]})

# Summary
tp=t_cur-t_inv; tpp=tp/t_inv*100 if t_inv else 0
tc=GREEN if tp>=0 else RED

section("Summary")
sk=st.columns(3)
kpi(sk, [
    ("Total Invested", f"₹{t_inv:,.0f}", "",      TEXT2),
    ("Current Value",  f"₹{t_cur:,.0f}", "",      BRAND),
    ("Unrealised P&L", f"₹{tp:+,.0f}",  f"{tpp:+.1f}%", tc),
])

section("Holdings")

def _style(row):
    try:
        v=float(str(row.get("P&L %","0")).replace("%","").replace("+",""))
        if v>0: return [""]*7+[f"color:{GREEN};font-weight:600",f"color:{GREEN};font-weight:600"]
        if v<0: return [""]*7+[f"color:{RED};font-weight:600",f"color:{RED};font-weight:600"]
    except Exception: pass
    return [""]*len(row)

st.dataframe(pd.DataFrame(rows).style.apply(_style,axis=1),
             use_container_width=True, hide_index=True)

alert("Prices update on ⟳ Refresh Prices. No prices will show until first refresh.", "info")
