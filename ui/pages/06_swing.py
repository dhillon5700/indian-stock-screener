"""Swing research module: daily report, single-stock analysis and links to the /swing views.

Educational research tool, not investment advice. Nothing here places orders.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st

st.set_page_config(page_title="Swing", layout="wide")

from ui.theme import *
from config.settings import Settings
from ui.components.sidebar import render_sidebar
from swing import DISCLAIMER, services

inject_css()
render_sidebar(st.session_state.get("settings", Settings()))

page_title("Swing research", "Momentum core portfolio · swing watchlist · single-stock analysis")
st.warning(DISCLAIMER + " This tool never places orders.")


@st.cache_resource
def _ctx():
    return services.build_context()


ctx = _ctx()
surv = services.survivorship(ctx)
if surv["warning"]:
    st.error(surv["warning"])

# Links work when the app is started with `python -m swing.main serve` (UI + /swing on one port).
st.markdown(
    "**Views:** "
    "[Daily report](/swing/shortlist?format=html) · "
    "[Today's setups](/swing/scan?format=html) · "
    "[Momentum](/swing/momentum?format=html) · "
    "[Data quality](/swing/quality?format=html) · "
    "[Universe](/swing/universe?format=html) · "
    "[Module home](/swing/)"
)
st.caption("Links need the combined server: `python -m swing.main serve`. "
           "With plain `streamlit run ui/app.py` the panels below still work.")

section("Analyze a stock")
sym = st.text_input("NSE symbol (e.g. TATAMOTORS, RELIANCE)", key="swing_symbol").strip()
if sym:
    try:
        from swing.pipeline.analyze import text_report

        a = services.analyze(ctx, sym)
        st.code(text_report(a), language=None)
        st.markdown(f"[Full analysis](/swing/analyze/{a['symbol']}?format=html) · [TradingView]({a['tradingview']})")
    except services.SymbolNotFoundError as exc:
        st.error(f"{exc}. Did you mean: {', '.join(exc.suggestions) or 'no close matches'}?")

section("Latest daily report")
try:
    r = services.shortlist(ctx)
    reg, m = r["regime"], r["momentum"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Report date", r["date"])
    c2.metric("Nifty vs 200-day avg", f"{100 * reg['nifty_vs_sma200_pct']:+.1f}%")
    c3.metric("Swing watchlist", len(r["watchlist"]))
    st.markdown(f"**Momentum:** {reg['momentum_rule']}  \n**Swing:** {reg['swing_rule']}")
    if m["rebalance_at_next_open"] and m["orders"]:
        st.markdown(f"**Rebalance at the next open ({m['next_session']}):** sell "
                    f"{[o['symbol'] for o in m['orders']['sell']] or 'nothing'}, buy {[o['symbol'] for o in m['orders']['buy']] or 'nothing'}")
    for w in r["warnings"][:8]:
        st.caption(f"⚠ {w}")
except services.NotReadyError:
    st.info("No daily report yet. Run `python -m swing.main daily` (or POST /swing/daily).")

st.caption(DISCLAIMER)
