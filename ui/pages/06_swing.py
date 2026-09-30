"""Swing research module — entry page (links to the /swing views).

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

page_title("Swing research", "End-of-day NSE swing setups · point-in-time Nifty 500 · honest evaluation")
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
    "[Today's setups](/swing/scan?format=html) · "
    "[Data quality](/swing/quality?format=html) · "
    "[Universe](/swing/universe?format=html) · "
    "[Module home](/swing/) · "
    "Shortlist, regime & dashboard arrive in Phases 6-7"
)
st.caption("Links need the combined server: `python -m swing.main serve`. "
           "With plain `streamlit run ui/app.py` the summaries below still work.")

section("Analyze a stock")
st.text_input("NSE symbol (e.g. TMPV, RELIANCE)", key="swing_symbol", disabled=True,
              help="Single-stock analysis arrives in Phase 6b.")

section("Data")
last = services.last_update(ctx)
if last is None:
    st.info("No data yet. Run `python -m swing.main update-data` (or POST /swing/update-data).")
else:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Last update", last["status"])
    c2.metric("Latest session", last["latest_session"])
    c3.metric("Duration", f"{last['duration_seconds']:.0f} s")
    c4.metric("Failures", len(last["failures"]))
    for f in last["failures"]:
        st.error(f"{f['step']}: {f['error']}")
    try:
        q = services.get_quality(ctx)
        s = q["summary"]
        st.markdown(f"**Quality (run {q['run_id']}):** {s['n_issues']} issues · "
                    f"errors {s['by_severity'].get('error', 0)} · warnings {s['by_severity'].get('warn', 0)} · "
                    f"{s.get('stocks_checked', 0)} stocks checked")
    except services.NotReadyError:
        st.caption("No quality report yet.")
    try:
        u = services.get_universe(ctx)
        st.markdown(f"**Nifty 500 on {u['date']}:** {u['count']} members · {u['by_cap_bucket']}")
    except services.NotReadyError:
        pass

st.caption(DISCLAIMER)
