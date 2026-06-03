"""Table formatting helpers."""
from __future__ import annotations
import pandas as pd
from ui.theme import GREEN, AMBER, RED


def format_screener_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    cols = ["Symbol","Name","Strategy","Composite Score","Win Prob %",
            "Pattern","Current Price","Buy Price","Target 1","Target 2",
            "Stop Loss","Upside %","Stage","Sector","Market Cap (Cr)"]
    cols = [c for c in cols if c in df.columns]
    out  = df[cols].copy()
    for c in ["Current Price","Buy Price","Target 1","Target 2","Stop Loss"]:
        if c in out.columns:
            out[c] = out[c].apply(lambda x: f"₹{x:,.1f}" if pd.notna(x) else "—")
    if "Composite Score" in out.columns:
        out["Composite Score"] = out["Composite Score"].apply(lambda x: f"{x:.0f}")
    if "Upside %" in out.columns:
        out["Upside %"] = out["Upside %"].apply(
            lambda x: f"+{x:.1f}%" if x >= 0 else f"{x:.1f}%")
    if "Market Cap (Cr)" in out.columns:
        out["Market Cap (Cr)"] = out["Market Cap (Cr)"].apply(
            lambda x: f"₹{x:,.0f}Cr" if pd.notna(x) and x > 0 else "—")
    return out


def format_fundamentals_table(fund) -> pd.DataFrame:
    if fund is None:
        return pd.DataFrame()
    rows = [
        ("Company",             fund.name),
        ("Sector",              fund.sector),
        ("Industry",            fund.industry),
        ("Market Cap",          f"₹{fund.market_cap:,.0f} Cr"),
        ("Current Price",       f"₹{fund.current_price:,.2f}"),
        ("P/E Ratio",           f"{fund.pe_ratio:.1f}×"            if fund.pe_ratio else "—"),
        ("P/B Ratio",           f"{fund.pb_ratio:.1f}×"            if fund.pb_ratio else "—"),
        ("ROE",                 f"{fund.roe*100:.1f}%"             if fund.roe else "—"),
        ("Debt / Equity",       f"{fund.debt_equity/100:.2f}"      if fund.debt_equity else "—"),
        ("Revenue Growth YoY",  f"{fund.revenue_growth_yoy*100:.1f}%" if fund.revenue_growth_yoy else "—"),
        ("Earnings Growth YoY", f"{fund.earnings_growth_yoy*100:.1f}%" if fund.earnings_growth_yoy else "—"),
        ("PEG Ratio",           f"{fund.peg_ratio:.2f}"            if fund.peg_ratio else "—"),
        ("EPS (TTM)",           f"₹{fund.eps_ttm:.2f}"             if fund.eps_ttm else "—"),
        ("52W High",            f"₹{fund.week52_high:,.2f}"),
        ("52W Low",             f"₹{fund.week52_low:,.2f}"),
        ("Promoter Holding",    f"{fund.promoter_holding*100:.1f}%" if fund.promoter_holding else "—"),
        ("Institutional",       f"{fund.institutional_holding*100:.1f}%" if fund.institutional_holding else "—"),
        ("Analyst Target",      f"₹{fund.analyst_target:,.2f}"     if fund.analyst_target else "—"),
        ("Beta",                f"{fund.beta:.2f}"                  if fund.beta else "—"),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def color_score(val: float) -> str:
    return GREEN if val >= 70 else (AMBER if val >= 50 else RED)
