"""Plotly charts — clean dark theme, consistent palette."""
from __future__ import annotations
from typing import Optional
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ui.theme import (BASE, SURFACE, SURFACE2, BORDER,
                      TEXT1, TEXT2, TEXT3,
                      GREEN, RED, AMBER, BLUE, BRAND,
                      CHART_BG, CHART_GRID, CHART_LINE, CHART_FONT)

_AXIS = dict(
    gridcolor=CHART_GRID, zerolinecolor=CHART_LINE,
    linecolor=BORDER, tickfont=dict(color=TEXT3, size=10),
    title_font=dict(color=TEXT2, size=11),
)
_LAYOUT = dict(
    paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
    font=CHART_FONT,
    legend=dict(
        bgcolor="rgba(22,27,34,0.9)", bordercolor=BORDER, borderwidth=1,
        font=dict(size=11, color=TEXT2), orientation="h", y=1.04, x=0,
    ),
    margin=dict(l=8, r=8, t=44, b=8),
    hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER, font_color=TEXT1, font_size=12),
)


def candlestick_with_indicators(
    df: pd.DataFrame, title: str = "",
    patterns=None, show_bb: bool = True,
    show_sma: bool = True, show_supertrend: bool = True,
) -> go.Figure:
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True,
        row_heights=[0.55, 0.15, 0.15, 0.15],
        vertical_spacing=0.015,
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price",
        increasing=dict(line=dict(color=GREEN, width=1), fillcolor=GREEN + "CC"),
        decreasing=dict(line=dict(color=RED,   width=1), fillcolor=RED   + "CC"),
        whiskerwidth=0.3,
    ), row=1, col=1)

    # Moving averages
    if show_sma:
        for col, color, lbl in [("sma50","#FBBF24","SMA 50"),
                                  ("sma150","#FB923C","SMA 150"),
                                  ("sma200","#F87171","SMA 200")]:
            if col in df.columns:
                fig.add_trace(go.Scatter(x=df.index, y=df[col], name=lbl,
                    line=dict(color=color, width=1.4), opacity=0.9), row=1, col=1)

    # Bollinger Bands
    if show_bb and "bb_upper" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["bb_upper"],
            line=dict(color=f"{BRAND}55", width=1), showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["bb_lower"],
            fill="tonexty", fillcolor=f"{BRAND}0D",
            line=dict(color=f"{BRAND}55", width=1), showlegend=False, name="BB"), row=1, col=1)

    # Supertrend
    if show_supertrend and "supertrend" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["supertrend"], name="Supertrend",
            line=dict(color="#A78BFA", width=1.5, dash="dot")), row=1, col=1)

    # Pattern annotations
    if patterns:
        for p in patterns:
            if p.detected and p.breakout_price > 0:
                fig.add_hline(y=p.breakout_price, line_dash="dash",
                    line_color=BLUE, line_width=1.2,
                    annotation_text=f"⚑ {p.pattern_name}  ₹{p.breakout_price:.1f}",
                    annotation_font_color=BLUE, annotation_font_size=10,
                    annotation_position="top left", row=1, col=1)

    # Volume
    up   = df["Close"] >= df["Open"]
    vcol = [f"{GREEN}99" if u else f"{RED}99" for u in up]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=vcol,
        showlegend=False, name="Volume"), row=2, col=1)

    # RSI
    if "rsi" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["rsi"],
            line=dict(color=BRAND, width=1.6), showlegend=False), row=3, col=1)
        for lvl, c in [(70, RED), (50, TEXT3), (30, GREEN)]:
            fig.add_hline(y=lvl, line_dash="dot", line_color=f"{c}55",
                line_width=1, row=3, col=1)

    # MACD
    if "macd" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["macd"],
            line=dict(color=BLUE, width=1.5), showlegend=False), row=4, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df.get("macd_signal", df["macd"]),
            line=dict(color="#F472B6", width=1.5), showlegend=False), row=4, col=1)
        if "macd_hist" in df.columns:
            h = df["macd_hist"]
            hc = [f"{GREEN}88" if v >= 0 else f"{RED}88" for v in h]
            fig.add_trace(go.Bar(x=df.index, y=h, marker_color=hc, showlegend=False), row=4, col=1)

    for r, lbl in [(1,"₹"), (2,"Vol"), (3,"RSI"), (4,"MACD")]:
        fig.update_yaxes(title_text=lbl, row=r, col=1, **_AXIS)
    fig.update_xaxes(rangeslider_visible=False, **_AXIS)

    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=TEXT1), x=0),
        height=820, **_LAYOUT,
    )
    return fig


def equity_curve_chart(strategy_equity, benchmark_equity,
                        strategy_name="Strategy", initial_capital=1_000_000):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.72, 0.28], vertical_spacing=0.04)

    fig.add_trace(go.Scatter(x=strategy_equity.index, y=strategy_equity,
        name=strategy_name, line=dict(color=BRAND, width=2.2),
        fill="tozeroy", fillcolor=f"{BRAND}12"), row=1, col=1)
    fig.add_trace(go.Scatter(x=benchmark_equity.index, y=benchmark_equity,
        name="Nifty 50", line=dict(color=TEXT2, width=1.5, dash="dot")), row=1, col=1)

    rm = strategy_equity.cummax()
    dd = (strategy_equity - rm) / rm * 100
    fig.add_trace(go.Scatter(x=dd.index, y=dd, fill="tozeroy",
        fillcolor=f"{RED}1A", line=dict(color=RED, width=1),
        showlegend=False), row=2, col=1)

    for r, lbl in [(1,"Value (₹)"), (2,"Drawdown %")]:
        fig.update_yaxes(title_text=lbl, row=r, col=1, **_AXIS)
    fig.update_xaxes(**_AXIS)
    fig.update_layout(
        title=dict(text=f"{strategy_name} vs Nifty 50", font=dict(size=13, color=TEXT1), x=0),
        height=480, **_LAYOUT,
    )
    return fig


def strategy_radar_chart(scores: dict) -> go.Figure:
    cats = list(scores.keys()); vals = list(scores.values())
    cats += [cats[0]]; vals += [vals[0]]
    fig = go.Figure(go.Scatterpolar(r=vals, theta=cats, fill="toself",
        line=dict(color=BRAND, width=2),
        fillcolor=f"{BRAND}20"))
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0,100], tickfont=dict(color=TEXT3, size=9),
                           gridcolor=CHART_GRID, linecolor=CHART_LINE),
            angularaxis=dict(tickfont=dict(color=TEXT2, size=11),
                            gridcolor=CHART_GRID, linecolor=CHART_LINE),
        ),
        height=320, **_LAYOUT,
    )
    return fig


def fii_dii_bar_chart(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return go.Figure()
    gc = lambda s: [f"{GREEN}CC" if v >= 0 else f"{RED}CC" for v in s]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["date"], y=df["fii_net_buy"],
        name="FII Net", marker_color=gc(df["fii_net_buy"]), marker_line_width=0))
    fig.add_trace(go.Bar(x=df["date"], y=df["dii_net_buy"],
        name="DII Net", marker_color=[f"{GREEN}77" if v >= 0 else f"{RED}77"
        for v in df["dii_net_buy"]], marker_line_width=0))
    fig.add_hline(y=0, line_color=CHART_LINE, line_width=1)
    fig.update_xaxes(**_AXIS); fig.update_yaxes(title_text="₹ Cr", **_AXIS)
    fig.update_layout(barmode="group", height=320,
        title=dict(text="FII / DII Net Flows", font=dict(size=13, color=TEXT1), x=0), **_LAYOUT)
    return fig


def sector_heatmap(df: pd.DataFrame) -> go.Figure:
    if df.empty or "Sector" not in df.columns:
        return go.Figure()
    sa = df.groupby("Sector")["Composite Score"].mean().sort_values(ascending=True)
    fig = go.Figure(go.Bar(
        x=sa.values, y=sa.index, orientation="h",
        marker=dict(color=sa.values, colorscale=[[0, RED], [0.5, AMBER], [1, GREEN]],
                   cmin=0, cmax=100, showscale=True,
                   colorbar=dict(title="", tickfont=dict(color=TEXT2, size=10),
                                thickness=10, len=0.9)),
        text=[f"{v:.0f}" for v in sa.values], textposition="outside",
        textfont=dict(color=TEXT2, size=11),
    ))
    fig.update_xaxes(range=[0, 110], **_AXIS)
    fig.update_yaxes(**_AXIS)
    fig.update_layout(height=max(260, len(sa)*36),
        title=dict(text="Score by Sector", font=dict(size=13, color=TEXT1), x=0),
        **_LAYOUT, margin=dict(l=8, r=60, t=44, b=8))
    return fig


def fibonacci_levels_chart(df: pd.DataFrame, swing_high: float, swing_low: float) -> go.Figure:
    ratios  = [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0]
    labels  = ["0%", "23.6%", "38.2%", "50%", "61.8%", "78.6%", "100%"]
    fcolors = [RED, AMBER, "#FBBF24", GREEN, BLUE, BRAND, TEXT3]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Price",
        line=dict(color=BLUE, width=1.8)))
    rng = swing_high - swing_low
    for r, lbl, c in zip(ratios, labels, fcolors):
        lvl = swing_high - r * rng
        fig.add_hline(y=lvl, line_dash="dot", line_color=f"{c}70", line_width=1,
            annotation_text=f"Fib {lbl}  ₹{lvl:,.1f}",
            annotation_font_color=c, annotation_font_size=10,
            annotation_position="right")
    fig.update_xaxes(**_AXIS); fig.update_yaxes(title_text="Price (₹)", **_AXIS)
    fig.update_layout(height=440,
        title=dict(text="Fibonacci Retracement", font=dict(size=13, color=TEXT1), x=0),
        **_LAYOUT, margin=dict(l=8, r=160, t=44, b=8))
    return fig
