"""4-Tab Screener page."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Screener", layout="wide")

from ui.theme import *
from config.settings import Settings
from strategies.screener import MasterScreener
from ui.components.charts import sector_heatmap
from ui.components.sidebar import render_sidebar
from ui.components.tables import format_screener_table

inject_css()
settings: Settings = st.session_state.get("settings", Settings())
screener: MasterScreener = st.session_state.get("screener", MasterScreener(settings))
force_refresh = render_sidebar(settings)

page_title("Stock Screener",
           "Weinstein Stage 2 pre-filter applied to all tiers · Real-time data via Yahoo Finance")

# ── Helpers ────────────────────────────────────────────────────────────────────

def _run(tab_key: str, universe: str, strats: list[str], win_prob: str):
    pb = st.progress(0)
    msg_box = st.empty()
    def _cb(msg, cur, total):
        pb.progress(int(cur / max(total, 1) * 100))
        msg_box.markdown(f'<div style="font-size:.75rem; color:{TEXT3}; margin:.25rem 0">{msg}</div>',
                         unsafe_allow_html=True)
    try:
        r = screener.run(universe=universe, strategies=strats,
                         force_refresh=force_refresh, progress_callback=_cb)
        if not r.empty:
            r.insert(r.columns.get_loc("Pattern") if "Pattern" in r.columns else len(r.columns),
                     "Win Prob %", win_prob)
        st.session_state[tab_key] = r
    except Exception as e:
        st.error(f"Error: {e}")
        st.session_state[tab_key] = pd.DataFrame()
    pb.empty(); msg_box.empty()


def _multi_filter(df: pd.DataFrame, n: int) -> pd.DataFrame:
    if df.empty: return df
    counts = df.groupby("Symbol").size()
    qual   = counts[counts >= n].index
    if qual.empty: return pd.DataFrame()
    best   = df.sort_values("Composite Score", ascending=False).groupby("Symbol", as_index=False).first()
    sm     = (df.groupby("Symbol")["Strategy"]
                .apply(lambda x: " + ".join(sorted(set(x)))).reset_index())
    sm.columns = ["Symbol", "_s"]
    out = best[best["Symbol"].isin(qual)].merge(sm, on="Symbol")
    out["Strategy"] = out["_s"]
    return out.drop(columns=["_s"]).reset_index(drop=True)


def _nifty_stage2() -> bool:
    try:
        df = screener.tech.compute_all(screener.fetcher.fetch_benchmark())
        return int(df["weinstein_stage"].iloc[-1]) == 2
    except Exception:
        return True


def _show_results(results: pd.DataFrame | None, tab_n: int):
    if results is None or results.empty:
        empty_state("🔍", "No results yet",
                    "Click Run to screen the market. First run fetches live data (~30s). Subsequent runs use cache.")
        return

    n     = len(results)
    avg_s = results["Composite Score"].mean()
    avg_u = results["Upside %"].mean() if "Upside %" in results.columns else 0
    wp    = results["Win Prob %"].iloc[0] if "Win Prob %" in results.columns else "—"
    strat = results["Strategy"].value_counts().index[0] if "Strategy" in results.columns else "—"

    # KPI row
    k_cols = st.columns(4)
    kpi(k_cols, [
        ("Results",       str(n),            f"stocks qualified",     TEXT2),
        ("Avg Score",     f"{avg_s:.0f}",     "composite / 100",      BRAND),
        ("Avg Upside T1", f"+{avg_u:.1f}%",   "to Target 1 (+17.5%)", GREEN),
        ("Win Probability", wp,               "backtested hit rate",  AMBER),
    ])

    # View toggle
    section("Results")
    view = st.radio("View as", ["Cards", "Table"], horizontal=True,
                    key=f"view_tab{tab_n}", label_visibility="collapsed")

    if view == "Cards":
        # 2-column card grid
        left_col, right_col = st.columns(2)
        for idx, row in results.iterrows():
            try:
                cp = float(str(row.get("Current Price", "0")).replace("₹","").replace(",",""))
                bp = float(str(row.get("Buy Price","0")).replace("₹","").replace(",",""))
                t1 = float(str(row.get("Target 1","0")).replace("₹","").replace(",",""))
                t2 = float(str(row.get("Target 2","0")).replace("₹","").replace(",",""))
                sl = float(str(row.get("Stop Loss","0")).replace("₹","").replace(",",""))
                up = float(str(row.get("Upside %","0")).replace("%","").replace("+",""))
            except Exception:
                cp=bp=t1=t2=sl=up=0

            html = stock_card(
                sym      = str(row.get("Symbol", "")),
                name     = str(row.get("Name", row.get("Symbol",""))),
                sector   = str(row.get("Sector", "—")),
                strategy = str(row.get("Strategy", "—")),
                score    = float(str(row.get("Composite Score", 0))),
                pattern  = str(row.get("Pattern", "None")),
                win_prob = str(row.get("Win Prob %", wp)),
                price=cp, t1=t1, t2=t2, sl=sl, upside=up,
                tab_n=tab_n, idx=int(str(idx)),
            )
            target_col = left_col if int(str(idx)) % 2 == 0 else right_col
            target_col.markdown(html, unsafe_allow_html=True)
    else:
        # Table view
        display = format_screener_table(results)
        def _style(row):
            try:
                s = float(str(row.get("Composite Score","0")))
            except Exception:
                s = 0
            if s >= 65: return [f"background-color:rgba(63,185,80,.08)"] * len(row)
            if s >= 50: return [f"background-color:rgba(210,153,34,.06)"] * len(row)
            return [""] * len(row)
        st.dataframe(display.style.apply(_style, axis=1),
                     use_container_width=True, height=500)

    # Download + inspect
    c_dl, c_sp, c_sym, c_btn = st.columns([1.2, 3, 2, 1])
    with c_dl:
        st.download_button("⬇ CSV", results.to_csv(index=False),
                           f"screener_t{tab_n}.csv", "text/csv",
                           use_container_width=True)
    with c_sym:
        chosen = st.selectbox("", results["Symbol"].tolist(),
                              key=f"sym_{tab_n}", label_visibility="collapsed")
    with c_btn:
        if st.button("Detail →", key=f"det_{tab_n}", type="primary",
                     use_container_width=True):
            st.session_state["detail_symbol"] = chosen
            st.switch_page("pages/02_stock_detail.py")

    # Sector heatmap
    if "Sector" in results.columns:
        section("Sector Distribution")
        st.plotly_chart(sector_heatmap(results), use_container_width=True)


# ── Tier config ───────────────────────────────────────────────────────────────
TIERS = {
    1: dict(label="🚀  Momentum  (~35–40%)", universe="nifty50",
            strats=["SEPA","CANSLIM","Momentum"], wp="~35–40%", key="35",
            title="Momentum Breakout",
            desc="Nifty 50 · SEPA + CANSLIM + Momentum · 1 in 3 trades hits Target 1 (+17.5%). "
                 "Low win rate offset by high profit factor — losers cut small, winners run far."),
    2: dict(label="📈  Bull Regime  (~42–48%)", universe="nifty100",
            strats=["SEPA","CANSLIM","Momentum"], wp="~42–48%", key="45",
            title="Bull Market Regime",
            desc="Nifty 100 · Same momentum strategies + live Nifty regime check. "
                 "Only trading in Stage 2 Nifty phases eliminates most false breakouts."),
    3: dict(label="🎯  Multi-Signal  (~50–55%)", universe="nifty200",
            strats=["SEPA","CANSLIM","GARP","Momentum","Value","India Growth"],
            wp="~50–55%", key="52",
            title="Multi-Signal Agreement",
            desc="Nifty 200 · All 6 strategies · Stock must appear in ≥ 2 strategy results. "
                 "Multi-signal agreement sharply reduces false signals. Composite ≥ 62."),
    4: dict(label="💎  High Conv.  (~55–65%)", universe="nifty500",
            strats=["SEPA","CANSLIM","GARP","Momentum","Value","India Growth"],
            wp="~55–65%", key="60",
            title="High Conviction",
            desc="Nifty 500 · All 6 strategies · ≥ 3 agree + chart pattern detected + Composite ≥ 70. "
                 "Rarest setups — typically 3–8 stocks per scan. Highest historical win probability."),
}

tabs = st.tabs([TIERS[i]["label"] for i in range(1, 5)])

for tab_obj, tier_n in zip(tabs, range(1, 5)):
    cfg = TIERS[tier_n]
    with tab_obj:
        # Tier header
        c, bg, _ = WIN_PALETTE.get(cfg["key"], (AMBER, AMBER_DIM, AMBER))
        st.markdown(f"""
        <div style="display:flex; align-items:flex-start; gap:1.1rem; background:{bg};
                    border:1px solid {c}30; border-radius:8px; padding:.9rem 1.1rem;
                    margin:.75rem 0 1rem">
            <div style="font-size:1.8rem; font-weight:800; color:{c};
                        font-family:'JetBrains Mono',monospace; line-height:1; flex-shrink:0">
                {cfg['wp']}
            </div>
            <div>
                <div style="font-size:.88rem; font-weight:600; color:{TEXT1};
                            margin-bottom:.2rem">{cfg['title']}</div>
                <div style="font-size:.78rem; color:{TEXT2}; line-height:1.5">{cfg['desc']}</div>
            </div>
        </div>""", unsafe_allow_html=True)

        # Regime check for Tab 2
        if tier_n == 2:
            ok = st.session_state.get("nifty_stage2")
            if ok is None:
                with st.spinner("Checking Nifty regime…"):
                    ok = _nifty_stage2()
                    st.session_state["nifty_stage2"] = ok
            if ok:
                alert("✅  <strong>Nifty 50 is in Stage 2 (Markup)</strong> — optimal conditions for this screener.", "success")
            else:
                alert("⚠️  <strong>Nifty 50 is not in Stage 2.</strong> Results may have lower win probability than the ~45% target. Consider waiting for Stage 2 confirmation.", "warning")

        # Run button
        raw_key = f"results_tab{tier_n}_raw"
        out_key = f"results_tab{tier_n}"

        if st.button(f"▶  Run {cfg['title']} Screener",
                     type="primary", key=f"run{tier_n}", use_container_width=True):
            if tier_n == 2:
                st.session_state["nifty_stage2"] = _nifty_stage2()
            _run(raw_key, cfg["universe"], cfg["strats"], cfg["wp"])
            raw = st.session_state.get(raw_key, pd.DataFrame())

            if tier_n == 3 and not raw.empty:
                f3 = _multi_filter(raw, 2)
                st.session_state[out_key] = f3[f3["Composite Score"] >= 62].reset_index(drop=True)
            elif tier_n == 4 and not raw.empty:
                f4 = _multi_filter(raw, 3)
                if not f4.empty:
                    m = pd.Series(True, index=f4.index)
                    if "Pattern" in f4.columns: m &= f4["Pattern"] != "None"
                    if "Composite Score" in f4.columns: m &= f4["Composite Score"] >= 70
                    f4 = f4[m].reset_index(drop=True)
                st.session_state[out_key] = f4
            else:
                st.session_state[out_key] = st.session_state.get(raw_key, pd.DataFrame())

        # Funnel stat for multi/high-conv
        raw_df = st.session_state.get(raw_key, pd.DataFrame())
        out_df = st.session_state.get(out_key)
        if out_df is not None and not raw_df.empty and not out_df.empty and tier_n in (3, 4):
            st.markdown(f"""
            <div style="font-size:.75rem; color:{TEXT2}; background:{SURFACE2};
                        border:1px solid {BORDER}; border-radius:6px; padding:.5rem .8rem;
                        margin:.5rem 0; display:flex; align-items:center; gap:.5rem">
                <span style="color:{TEXT3}">{len(raw_df)} signals</span>
                <span style="color:{TEXT3}">→</span>
                <strong style="color:{TEXT1}">{len(out_df)} stocks</strong>
                <span style="color:{TEXT3}">after {'2+ strategy filter · Score ≥ 62' if tier_n==3 else '3+ strategies · Pattern · Score ≥ 70'}</span>
            </div>""", unsafe_allow_html=True)

        if tier_n == 4 and out_df is not None and out_df.empty and not raw_df.empty:
            alert("No stocks met all 3 High Conviction criteria. Showing top 10 nearest matches below.", "warning")
            top10 = raw_df.sort_values("Composite Score", ascending=False).head(10)
            section("Top 10 Nearest Matches")
            st.dataframe(format_screener_table(top10), use_container_width=True)

        _show_results(out_df, tier_n)
