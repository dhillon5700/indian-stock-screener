"""Sidebar — clean icon-based design."""
from __future__ import annotations
import streamlit as st
from config.settings import Settings
from ui.theme import SURFACE, BORDER, TEXT1, TEXT2, TEXT3, BRAND, GREEN, AMBER, BASE


def render_sidebar(settings: Settings) -> bool:
    """Render sidebar. Returns force_refresh flag."""

    # Logo
    st.sidebar.markdown(f"""
    <div style="display:flex; align-items:center; gap:.65rem; padding:.25rem 0 1.25rem">
        <div style="width:34px; height:34px; background:{BRAND}; border-radius:8px;
                    display:flex; align-items:center; justify-content:center; flex-shrink:0">
            <span style="font-size:1.1rem; line-height:1">📈</span>
        </div>
        <div>
            <div style="font-size:.88rem; font-weight:700; color:{TEXT1}; line-height:1.1">
                Stock Screener
            </div>
            <div style="font-size:.68rem; color:{TEXT3}; margin-top:.1rem">Indian Markets · NSE/BSE</div>
        </div>
    </div>""", unsafe_allow_html=True)

    st.sidebar.markdown(f'<hr style="border:none; border-top:1px solid {BORDER}; margin:.25rem 0 1rem"/>', unsafe_allow_html=True)

    # Nav label
    st.sidebar.markdown(f'<div style="font-size:.67rem; font-weight:700; color:{TEXT3}; text-transform:uppercase; letter-spacing:.1em; margin-bottom:.5rem; padding: 0 .25rem">Navigation</div>', unsafe_allow_html=True)

    # Win-rate tier reference
    st.sidebar.markdown(f"""
    <div style="background:{BASE}; border:1px solid {BORDER}; border-radius:8px;
                padding:.7rem .85rem; margin-bottom:1rem">
        <div style="font-size:.67rem; font-weight:700; color:{TEXT3}; text-transform:uppercase;
                    letter-spacing:.1em; margin-bottom:.6rem">Screener Tiers</div>
        <div style="display:flex; flex-direction:column; gap:.4rem">
            <div style="display:flex; justify-content:space-between; align-items:center">
                <span style="font-size:.78rem; color:{TEXT2}">🚀 Momentum</span>
                <span style="font-size:.72rem; font-weight:700; color:{AMBER}; background:rgba(210,153,34,.12);
                             padding:.1rem .4rem; border-radius:4px">~35%</span>
            </div>
            <div style="display:flex; justify-content:space-between; align-items:center">
                <span style="font-size:.78rem; color:{TEXT2}">📈 Bull Regime</span>
                <span style="font-size:.72rem; font-weight:700; color:#E09217; background:rgba(224,146,23,.12);
                             padding:.1rem .4rem; border-radius:4px">~45%</span>
            </div>
            <div style="display:flex; justify-content:space-between; align-items:center">
                <span style="font-size:.78rem; color:{TEXT2}">🎯 Multi-Signal</span>
                <span style="font-size:.72rem; font-weight:700; color:#4CAF50; background:rgba(76,175,80,.12);
                             padding:.1rem .4rem; border-radius:4px">~52%</span>
            </div>
            <div style="display:flex; justify-content:space-between; align-items:center">
                <span style="font-size:.78rem; color:{TEXT2}">💎 High Conv.</span>
                <span style="font-size:.72rem; font-weight:700; color:{GREEN}; background:rgba(63,185,80,.12);
                             padding:.1rem .4rem; border-radius:4px">~60%</span>
            </div>
        </div>
    </div>""", unsafe_allow_html=True)

    st.sidebar.markdown(f'<hr style="border:none; border-top:1px solid {BORDER}; margin:.25rem 0 1rem"/>', unsafe_allow_html=True)

    force_refresh = st.sidebar.button(
        "⟳  Refresh Data", use_container_width=True,
        help="Clear cache and re-fetch live data",
    )

    st.sidebar.markdown(f'<hr style="border:none; border-top:1px solid {BORDER}; margin:1rem 0"/>', unsafe_allow_html=True)

    with st.sidebar.expander("⚙️  Settings"):
        settings.min_composite_score = st.slider(
            "Min Score", 0, 100, int(settings.min_composite_score),
            help="Minimum composite score (0–100)",
        )
        settings.max_results_display = st.slider(
            "Max Results", 10, 100, settings.max_results_display,
        )
        settings.sentiment_backend = st.radio(
            "Sentiment", ["vader", "finbert"],
            index=0 if settings.sentiment_backend == "vader" else 1,
            help="VADER = fast; FinBERT = accurate (~420 MB)",
        )

    st.sidebar.markdown(f"""
    <div style="font-size:.68rem; color:{TEXT3}; line-height:1.7; margin-top:1.5rem; padding:0 .1rem">
        Data via Yahoo Finance · NSE API<br>
        Educational use only. Not advice.
    </div>""", unsafe_allow_html=True)

    return force_refresh
