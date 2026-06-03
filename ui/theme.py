"""
Design system — GitHub Dark inspired palette.
One brand colour (violet), minimal decoration, data-forward.
"""
from __future__ import annotations
import streamlit as st

# ── Colour tokens ────────────────────────────────────────────────────────────
BASE     = "#0D1117"   # page background
SURFACE  = "#161B22"   # card / panel
SURFACE2 = "#21262D"   # input / secondary surface
BORDER   = "#30363D"   # default border
BORDER2  = "#21262D"   # subtle border

TEXT1    = "#E6EDF3"   # primary text
TEXT2    = "#8B949E"   # secondary text
TEXT3    = "#484F58"   # muted / disabled

BRAND    = "#7C3AED"   # violet — brand accent
BRAND_DIM= "rgba(124,58,237,0.14)"
BRAND_MID= "rgba(124,58,237,0.28)"

GREEN    = "#3FB950"   # positive / success
GREEN_DIM= "rgba(63,185,80,0.12)"
RED      = "#F85149"   # negative / danger
RED_DIM  = "rgba(248,81,73,0.12)"
AMBER    = "#D29922"   # warning
AMBER_DIM= "rgba(210,153,34,0.12)"
BLUE     = "#58A6FF"   # info / link

WIN_PALETTE = {
    "35": (AMBER,       AMBER_DIM,  "#D29922"),
    "45": ("#E09217",   "rgba(224,146,23,0.12)",  "#E09217"),
    "52": ("#4CAF50",   "rgba(76,175,80,0.12)",   "#4CAF50"),
    "60": (GREEN,       GREEN_DIM,  GREEN),
}

CHART_BG    = "rgba(0,0,0,0)"
CHART_GRID  = "rgba(255,255,255,0.04)"
CHART_LINE  = "rgba(255,255,255,0.12)"
CHART_FONT  = dict(family="Inter, -apple-system, sans-serif", color=TEXT2)

# ── Global CSS ───────────────────────────────────────────────────────────────
_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* Reset + base */
html, body, [class*="css"], .stApp {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    background-color: {BASE} !important;
    color: {TEXT1} !important;
}}

/* Page container */
.block-container {{
    max-width: 1360px !important;
    padding: 1.75rem 2rem 4rem !important;
}}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {{
    background: {SURFACE} !important;
    border-right: 1px solid {BORDER} !important;
    width: 260px !important;
}}
section[data-testid="stSidebar"] .block-container {{
    padding: 1.25rem 1rem !important;
}}

/* ── Typography ── */
h1, h2, h3, h4 {{
    font-family: 'Inter', sans-serif !important;
    color: {TEXT1} !important;
    letter-spacing: -0.02em !important;
}}
h1 {{ font-size: 1.75rem !important; font-weight: 700 !important; margin-bottom: .25rem !important; }}
h2 {{ font-size: 1.15rem !important; font-weight: 600 !important; }}
h3 {{ font-size: .95rem !important;  font-weight: 600 !important; }}
p, li, span {{ font-size: .875rem !important; color: {TEXT2} !important; }}
code, pre {{ font-family: 'JetBrains Mono', monospace !important; }}

/* ── Buttons ── */
.stButton > button {{
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: .83rem !important;
    border-radius: 6px !important;
    padding: .45rem 1.1rem !important;
    transition: all .15s ease !important;
    border: 1px solid {BORDER} !important;
}}
/* Primary */
.stButton > button[kind="primary"] {{
    background: {BRAND} !important;
    color: #fff !important;
    border-color: {BRAND} !important;
    box-shadow: 0 1px 3px rgba(124,58,237,.35) !important;
}}
.stButton > button[kind="primary"]:hover {{
    background: #6D28D9 !important;
    box-shadow: 0 3px 10px rgba(124,58,237,.5) !important;
    transform: translateY(-1px) !important;
}}
/* Secondary */
.stButton > button[kind="secondary"] {{
    background: {SURFACE2} !important;
    color: {TEXT2} !important;
}}
.stButton > button[kind="secondary"]:hover {{
    background: {BORDER} !important;
    color: {TEXT1} !important;
}}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {{
    background: {SURFACE} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 8px !important;
    padding: .25rem !important;
    gap: 2px !important;
}}
.stTabs [data-baseweb="tab"] {{
    border-radius: 6px !important;
    font-size: .83rem !important;
    font-weight: 500 !important;
    color: {TEXT2} !important;
    padding: .42rem .9rem !important;
    border: none !important;
    transition: all .15s !important;
}}
.stTabs [aria-selected="true"] {{
    background: {BRAND} !important;
    color: #fff !important;
    font-weight: 600 !important;
}}
.stTabs [data-baseweb="tab"]:hover:not([aria-selected="true"]) {{
    background: {SURFACE2} !important;
    color: {TEXT1} !important;
}}

/* ── Inputs ── */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-baseweb="select"] > div,
[data-baseweb="textarea"] textarea {{
    background: {SURFACE2} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 6px !important;
    color: {TEXT1} !important;
    font-size: .875rem !important;
    transition: border-color .15s !important;
}}
[data-testid="stTextInput"] input:focus,
[data-testid="stNumberInput"] input:focus {{
    border-color: {BRAND} !important;
    box-shadow: 0 0 0 3px {BRAND_DIM} !important;
    outline: none !important;
}}

/* ── Select label ── */
[data-baseweb="select"] [data-testid="stMarkdownContainer"] p {{
    color: {TEXT1} !important;
}}

/* ── Slider ── */
[data-testid="stSlider"] [role="slider"] {{
    background: {BRAND} !important;
    border: 2px solid {BRAND} !important;
    box-shadow: 0 0 0 3px {BRAND_DIM} !important;
}}
[data-testid="stSlider"] > div > div > div {{
    background: {BRAND} !important;
}}

/* ── Radio ── */
[data-testid="stRadio"] label {{
    font-size: .83rem !important;
    color: {TEXT2} !important;
    cursor: pointer !important;
    padding: .3rem .6rem !important;
    border-radius: 5px !important;
    transition: all .15s !important;
}}
[data-testid="stRadio"] label:hover {{ color: {TEXT1} !important; }}

/* ── Metric (native) ── */
[data-testid="metric-container"] {{
    background: {SURFACE} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 8px !important;
    padding: .9rem 1rem !important;
}}
[data-testid="metric-container"] label {{
    font-size: .72rem !important;
    font-weight: 600 !important;
    color: {TEXT3} !important;
    text-transform: uppercase !important;
    letter-spacing: .07em !important;
}}
[data-testid="stMetricValue"] {{
    font-size: 1.4rem !important;
    font-weight: 700 !important;
    color: {TEXT1} !important;
}}

/* ── Dataframe / tables ── */
.stDataFrame {{ border-radius: 8px !important; overflow: hidden !important; }}
.stDataFrame thead tr th {{
    background: {SURFACE2} !important;
    color: {TEXT2} !important;
    font-size: .72rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: .06em !important;
    border-bottom: 1px solid {BORDER} !important;
    padding: .55rem .8rem !important;
    white-space: nowrap !important;
}}
.stDataFrame tbody tr {{ border-bottom: 1px solid {BORDER2} !important; }}
.stDataFrame tbody tr:hover {{ background: rgba(124,58,237,.06) !important; }}
.stDataFrame tbody td {{
    font-size: .83rem !important;
    padding: .5rem .8rem !important;
    color: {TEXT1} !important;
}}

/* ── Expander ── */
[data-testid="stExpander"] {{
    background: {SURFACE} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 8px !important;
    margin-bottom: .5rem !important;
}}
[data-testid="stExpander"] summary {{
    font-size: .85rem !important;
    font-weight: 500 !important;
    color: {TEXT2} !important;
    padding: .65rem .9rem !important;
}}
[data-testid="stExpander"] summary:hover {{ color: {TEXT1} !important; }}

/* ── Progress bar ── */
[data-testid="stProgressBar"] > div > div {{
    background: linear-gradient(90deg, {BRAND} 0%, #A855F7 100%) !important;
    border-radius: 99px !important;
}}
[data-testid="stProgressBar"] > div {{
    background: {SURFACE2} !important;
    border-radius: 99px !important;
    height: 4px !important;
}}

/* ── Spinner ── */
[data-testid="stSpinner"] > div {{
    border-top-color: {BRAND} !important;
    border-right-color: {BRAND_MID} !important;
}}

/* ── Alerts ── */
[data-testid="stAlert"] {{
    border-radius: 8px !important;
    font-size: .85rem !important;
    border-width: 0 0 0 3px !important;
}}

/* ── Divider ── */
hr {{ border-color: {BORDER} !important; margin: 1.25rem 0 !important; }}

/* ── Download button ── */
[data-testid="stDownloadButton"] > button {{
    background: {SURFACE2} !important;
    border: 1px solid {BORDER} !important;
    color: {TEXT2} !important;
    font-size: .8rem !important;
    border-radius: 6px !important;
    padding: .4rem .9rem !important;
}}
[data-testid="stDownloadButton"] > button:hover {{
    background: {BORDER} !important;
    color: {TEXT1} !important;
}}

/* ── Scrollbar ── */
::-webkit-scrollbar {{ width: 5px; height: 5px; }}
::-webkit-scrollbar-track {{ background: {BASE}; }}
::-webkit-scrollbar-thumb {{ background: {SURFACE2}; border-radius: 99px; }}
::-webkit-scrollbar-thumb:hover {{ background: {BORDER}; }}

/* ── Hide Streamlit branding ── */
#MainMenu, footer, header {{ visibility: hidden; }}
[data-testid="stToolbar"] {{ display: none; }}
</style>
"""


def inject_css():
    st.markdown(_CSS, unsafe_allow_html=True)


# ── Reusable components ───────────────────────────────────────────────────────

def page_title(title: str, subtitle: str = ""):
    sub_html = (f'<p style="margin:.25rem 0 0; font-size:.88rem; color:{TEXT2}">{subtitle}</p>'
                if subtitle else "")
    st.markdown(f"""
    <div style="margin-bottom:1.5rem; padding-bottom:1rem; border-bottom:1px solid {BORDER}">
        <h1 style="margin:0">{title}</h1>
        {sub_html}
    </div>""", unsafe_allow_html=True)


def section(label: str, color: str = BRAND):
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:.5rem; margin:1.5rem 0 .75rem">
        <span style="display:block; width:3px; height:14px; background:{color};
                     border-radius:99px; flex-shrink:0"></span>
        <span style="font-size:.72rem; font-weight:700; color:{TEXT2};
                     text-transform:uppercase; letter-spacing:.1em">{label}</span>
    </div>""", unsafe_allow_html=True)


def kpi(cols, items):
    """items = [(label, value, sub, color), ...]"""
    for col, (label, value, sub, color) in zip(cols, items):
        with col:
            sub_html = (f'<div style="font-size:.72rem; color:{color}; font-weight:600; margin-top:.2rem">{sub}</div>'
                        if sub else "")
            st.markdown(f"""
            <div style="background:{SURFACE}; border:1px solid {BORDER}; border-radius:8px;
                        padding:.9rem 1rem; height:100%">
                <div style="font-size:.68rem; font-weight:700; color:{TEXT3};
                            text-transform:uppercase; letter-spacing:.08em; margin-bottom:.3rem">{label}</div>
                <div style="font-size:1.45rem; font-weight:700; color:{TEXT1}; line-height:1">{value}</div>
                {sub_html}
            </div>""", unsafe_allow_html=True)


def badge(text: str, color: str = BRAND, bg: str = BRAND_DIM) -> str:
    return (f'<span style="display:inline-block; padding:.15rem .5rem; border-radius:4px; '
            f'font-size:.7rem; font-weight:600; color:{color}; background:{bg}; '
            f'border:1px solid {color}30; white-space:nowrap">{text}</span>')


def win_badge(pct_key: str) -> str:
    color, bg, _ = WIN_PALETTE.get(pct_key, (AMBER, AMBER_DIM, AMBER))
    labels = {"35": "~35–40% Win", "45": "~42–48% Win", "52": "~50–55% Win", "60": "~55–65% Win"}
    return badge(labels.get(pct_key, pct_key), color, bg)


def stock_card(sym: str, name: str, sector: str, strategy: str,
               score: float, pattern: str, win_prob: str,
               price: float, t1: float, t2: float, sl: float,
               upside: float, tab_n: int, idx: int) -> str:
    score_pct = int(min(score, 100))
    score_color = GREEN if score >= 65 else (AMBER if score >= 50 else RED)
    upside_color = GREEN if upside > 0 else RED
    pat_html = (f'<span style="background:{BRAND_DIM}; color:#A78BFA; border:1px solid {BRAND}40; '
                f'border-radius:4px; font-size:.68rem; font-weight:600; padding:.12rem .45rem">{pattern}</span>'
                if pattern and pattern != "None" else "")
    sl_pct = (sl - price) / price * 100 if price else 0

    return f"""
    <div style="background:{SURFACE}; border:1px solid {BORDER}; border-radius:10px;
                padding:1rem 1.1rem; margin-bottom:.6rem; transition:border-color .15s"
         onmouseover="this.style.borderColor='#30363D'" onmouseout="this.style.borderColor='{BORDER}'">

        <!-- Header row -->
        <div style="display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:.65rem">
            <div>
                <div style="font-size:.95rem; font-weight:700; color:{TEXT1}; line-height:1">{name}</div>
                <div style="font-size:.72rem; color:{TEXT3}; margin-top:.2rem; font-family:'JetBrains Mono',monospace">{sym}</div>
            </div>
            <div style="text-align:right">
                <div style="font-size:1.1rem; font-weight:700; color:{TEXT1}">₹{price:,.2f}</div>
                <div style="font-size:.72rem; color:{TEXT3}">{sector}</div>
            </div>
        </div>

        <!-- Score bar -->
        <div style="margin-bottom:.7rem">
            <div style="display:flex; justify-content:space-between; margin-bottom:.25rem">
                <span style="font-size:.68rem; color:{TEXT3}; font-weight:600; text-transform:uppercase; letter-spacing:.07em">Score</span>
                <span style="font-size:.72rem; font-weight:700; color:{score_color}">{score_pct}/100</span>
            </div>
            <div style="background:{SURFACE2}; border-radius:99px; height:4px; overflow:hidden">
                <div style="width:{score_pct}%; height:100%; background:{score_color}; border-radius:99px"></div>
            </div>
        </div>

        <!-- Badges -->
        <div style="display:flex; gap:.35rem; flex-wrap:wrap; margin-bottom:.75rem; align-items:center">
            <span style="background:{SURFACE2}; color:{TEXT2}; border:1px solid {BORDER};
                         border-radius:4px; font-size:.68rem; font-weight:600; padding:.12rem .45rem">{strategy}</span>
            {pat_html}
            <span style="background:{GREEN_DIM}; color:{GREEN}; border:1px solid {GREEN}30;
                         border-radius:4px; font-size:.68rem; font-weight:600; padding:.12rem .45rem">Win: {win_prob}</span>
        </div>

        <!-- Trade grid -->
        <div style="display:grid; grid-template-columns:1fr 1fr 1fr 1fr; gap:.4rem;
                    background:{SURFACE2}; border-radius:6px; padding:.6rem .75rem">
            <div>
                <div style="font-size:.6rem; color:{TEXT3}; font-weight:600; text-transform:uppercase; letter-spacing:.07em">Entry</div>
                <div style="font-size:.82rem; font-weight:600; color:{TEXT1}; font-family:'JetBrains Mono',monospace">₹{price:,.0f}</div>
            </div>
            <div>
                <div style="font-size:.6rem; color:{TEXT3}; font-weight:600; text-transform:uppercase; letter-spacing:.07em">Target 1</div>
                <div style="font-size:.82rem; font-weight:600; color:{GREEN}; font-family:'JetBrains Mono',monospace">₹{t1:,.0f}</div>
                <div style="font-size:.6rem; color:{GREEN}">+{upside:.1f}%</div>
            </div>
            <div>
                <div style="font-size:.6rem; color:{TEXT3}; font-weight:600; text-transform:uppercase; letter-spacing:.07em">Target 2</div>
                <div style="font-size:.82rem; font-weight:600; color:#86EFAC; font-family:'JetBrains Mono',monospace">₹{t2:,.0f}</div>
            </div>
            <div>
                <div style="font-size:.6rem; color:{TEXT3}; font-weight:600; text-transform:uppercase; letter-spacing:.07em">Stop Loss</div>
                <div style="font-size:.82rem; font-weight:600; color:{RED}; font-family:'JetBrains Mono',monospace">₹{sl:,.0f}</div>
                <div style="font-size:.6rem; color:{RED}">{sl_pct:.1f}%</div>
            </div>
        </div>
    </div>"""


def empty_state(icon: str, title: str, subtitle: str):
    st.markdown(f"""
    <div style="background:{SURFACE}; border:1px solid {BORDER}; border-radius:10px;
                padding:3rem 2rem; text-align:center; margin-top:1rem">
        <div style="font-size:2.25rem; margin-bottom:.75rem; opacity:.5">{icon}</div>
        <div style="font-size:.95rem; font-weight:600; color:{TEXT1}; margin-bottom:.35rem">{title}</div>
        <div style="font-size:.83rem; color:{TEXT2}; max-width:360px; margin:0 auto; line-height:1.6">{subtitle}</div>
    </div>""", unsafe_allow_html=True)


def alert(text: str, kind: str = "info"):
    colors = {"info": (BLUE, "rgba(88,166,255,.1)"),
              "success": (GREEN, GREEN_DIM),
              "warning": (AMBER, AMBER_DIM),
              "danger": (RED, RED_DIM)}
    c, bg = colors.get(kind, colors["info"])
    st.markdown(f"""
    <div style="background:{bg}; border-left:3px solid {c}; border-radius:6px;
                padding:.65rem .9rem; font-size:.83rem; color:{TEXT2}; margin:.5rem 0">
        {text}
    </div>""", unsafe_allow_html=True)
