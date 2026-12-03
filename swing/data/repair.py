"""Repair Yahoo histories whose split/bonus record disagrees with NSE.

Found on live data (2026-09-30): when a company does a bonus and a face-value
split on the same day, Yahoo often records only one of them (e.g. BAJFINANCE
2025-06-16: NSE bonus 4:1 + split 2:1 = 10x, Yahoo 2x; CGCL 2024-03-05: 4x vs 2x).
Depending on the case Yahoo's adjusted prices, its split column, or both are wrong.

Policy (``update.repair_split_mismatches``): a Yahoo symbol whose split record
disagrees with NSE's combined announcement is rebuilt from NSE bhavcopy + NSE
announcements, but only when that rebuilt series passes three checks:

1. bhavcopy covers at least ``repair_min_coverage`` of the Yahoo sessions;
2. every split-like overnight gap in the raw bhavcopy prices is explained by an
   announcement (no unrecorded action);
3. after the last mismatched ex-date the rebuilt closes agree with Yahoo's
   (median difference below ``repair_agreement_tolerance``) — same instrument.

Repaired symbols switch to ``price_source = bhavcopy_repaired`` and are then
maintained from bhavcopy. Every repair (and every refusal) is reported; nothing
is changed silently.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from swing.common.config import Config
from swing.data.corporate_actions import adjust_from_bhavcopy, gap_candidates
from swing.data.sources.bhavcopy_source import _one_row_per_day


@dataclass
class Mismatch:
    symbol: str
    ex_date: pd.Timestamp
    nse_ratio: float
    yahoo_ratio: float


def find_mismatches(frame: pd.DataFrame, announced: pd.DataFrame, symbol: str, tol: float) -> list[Mismatch]:
    """Announced split/bonus dates (combined per day) where Yahoo's split column differs."""
    if frame is None or frame.empty or announced is None or announced.empty:
        return []
    a = announced[announced["symbol"] == symbol]
    if a.empty:
        return []
    a = a.assign(ex_date=pd.to_datetime(a["ex_date"])).groupby("ex_date", as_index=False)["ratio"].prod()
    dates = pd.to_datetime(frame["date"])
    out = []
    for r in a.itertuples(index=False):
        if not (dates.min() < r.ex_date <= dates.max()):
            continue
        row = frame[dates == r.ex_date]
        yr = float(row["split_ratio"].iloc[0]) if not row.empty else 1.0
        if abs(yr - r.ratio) / r.ratio > tol:
            out.append(Mismatch(symbol, r.ex_date, float(r.ratio), yr))
    return out


def try_repair(
    symbol: str, yahoo: pd.DataFrame, bhav_rows: pd.DataFrame, announced: pd.DataFrame,
    mismatches: list[Mismatch], cfg: Config,
) -> tuple[Optional[pd.DataFrame], str]:
    """Return ``(rebuilt_frame, reason)``; the frame is ``None`` when a check fails."""
    u = cfg["update"]
    if bhav_rows is None or bhav_rows.empty:
        return None, "no bhavcopy rows (run --bhavcopy-full)"
    rows = _one_row_per_day(bhav_rows.sort_values("date"))
    y_dates = set(pd.to_datetime(yahoo["date"]))
    coverage = len(y_dates & set(pd.to_datetime(rows["date"]))) / max(len(y_dates), 1)
    if coverage < float(u["repair_min_coverage"]):
        return None, f"bhavcopy covers only {coverage:.0%} of Yahoo sessions"
    ann = announced[announced["symbol"] == symbol]
    gaps = gap_candidates(rows.assign(symbol=symbol), cfg)
    explained = set(pd.to_datetime(ann["ex_date"]))
    unexplained = [str(pd.Timestamp(d).date()) for d in gaps["ex_date"] if pd.Timestamp(d) not in explained]
    if unexplained:
        return None, f"bhavcopy has split-like gaps with no NSE announcement: {unexplained[:5]}"
    rebuilt = adjust_from_bhavcopy(rows, ann)
    last_ex = max(m.ex_date for m in mismatches)
    m = yahoo.assign(date=pd.to_datetime(yahoo["date"]))[["date", "close"]].merge(
        rebuilt[["date", "close"]], on="date", suffixes=("_y", "_b"))
    after = m[m["date"] > last_ex]
    if len(after) >= 5:
        diff = float(np.median(np.abs(after["close_b"] / after["close_y"] - 1)))
        if diff > float(u["repair_agreement_tolerance"]):
            return None, f"rebuilt closes differ from Yahoo by {diff:.2%} after {last_ex.date()} (different instrument?)"
    detail = "; ".join(f"{x.ex_date.date()}: NSE {x.nse_ratio:g}x vs Yahoo {x.yahoo_ratio:g}x" for x in mismatches)
    return rebuilt.assign(source="bhavcopy"), f"rebuilt from bhavcopy + NSE announcements ({detail})"
