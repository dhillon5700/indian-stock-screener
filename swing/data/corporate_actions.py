"""Split and bonus handling.

Convention: a *ratio* is new shares per old share (2.0 for a 1:1 bonus or a
2-for-1 split). For a row dated ``t``::

    adj_factor[t] = 1 / product(ratio for every action with ex_date > t)
    close[t]      = raw_close[t] * adj_factor[t]
    volume[t]     = raw_volume[t] / adj_factor[t]

Dividends are deliberately *not* adjusted, so levels match trading charts.

Sources of actions:

* Yahoo's ``Stock Splits`` column (bonuses appear as splits) for Yahoo histories;
* NSE corporate-action announcements, which adjust bhavcopy-built histories.

NSE's bhavcopy ``PREV_CLOSE`` is *not* adjusted on ex-dates (verified in the
full, UDiFF and legacy formats), so it cannot be used to infer actions. Price
gaps (``close[t-1] / open[t]`` snapping to a simple fraction) are only
*candidates*: the quality report flags gaps with no announcement and
announcements with no gap, but gaps are never applied automatically.
"""
from __future__ import annotations

import logging
import re
from fractions import Fraction
from typing import Optional

import numpy as np
import pandas as pd

from swing.common.config import Config
from swing.data.sources.base import STOCK_COLUMNS

log = logging.getLogger("swing.data.corporate_actions")

ACTION_COLUMNS = ["symbol", "ex_date", "kind", "ratio", "source", "detail"]


def snap_ratio(value: float, max_denominator: int, tolerance: float) -> Optional[float]:
    """Snap ``value`` to the nearest simple fraction, or ``None`` if none is close enough."""
    if not np.isfinite(value) or value <= 0:
        return None
    frac = Fraction(value).limit_denominator(max_denominator)
    snapped = float(frac)
    if abs(snapped - value) / value <= tolerance:
        return snapped
    return None


def gap_candidates(rows: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Possible split/bonus ex-dates from overnight gaps in one symbol's raw bhavcopy rows.

    ``rows`` needs ``date``, raw ``open`` and ``close``, one row per date. A candidate
    is ``close[t-1] / open[t] >= gap_min_ratio`` that snaps to a simple fraction.
    Candidates are for review only; they are never applied.
    """
    ca = cfg["corporate_actions"]
    min_ratio = float(ca["gap_min_ratio"])
    max_den = int(ca["max_denominator"])
    tol = float(ca["snap_tolerance"])
    g = rows.sort_values("date").reset_index(drop=True)
    ratio = g["close"].shift(1) / g["open"]
    out = []
    for i in np.flatnonzero((ratio >= min_ratio).to_numpy()):
        snapped = snap_ratio(float(ratio.iloc[i]), max_den, tol)
        if snapped is None:
            continue
        out.append({
            "symbol": g["symbol"].iloc[i] if "symbol" in g else None,
            "ex_date": g["date"].iloc[i],
            "kind": "gap_candidate",
            "ratio": snapped,
            "source": "bhavcopy_gap",
            "detail": f"close[t-1]/open[t] = {ratio.iloc[i]:.4f}",
        })
    return pd.DataFrame(out, columns=ACTION_COLUMNS)


_BONUS_RE = re.compile(r"bonus\s*(?:issue)?\s*[-\u2013:]*\s*(\d+)\s*:\s*(\d+)", re.IGNORECASE)
_SPLIT_RE = re.compile(
    r"split.*?from\s+r[es]\.?\s*([\d.]+)\s*/?-?.*?to\s+r[es]\.?\s*([\d.]+)", re.IGNORECASE | re.DOTALL
)


def parse_action_subject(subject: str) -> list[tuple[str, float]]:
    """Parse an NSE corporate-action subject into ``[(kind, ratio), ...]``.

    ``"Bonus 1:2"`` -> ``[("bonus", 1.5)]`` (a new shares for every b held: (a+b)/b).
    ``"Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share"``
    -> ``[("split", 5.0)]``. Dividends and other actions return ``[]``.
    """
    found: list[tuple[str, float]] = []
    for a, b in _BONUS_RE.findall(subject):
        a_i, b_i = int(a), int(b)
        if b_i > 0:
            found.append(("bonus", (a_i + b_i) / b_i))
    m = _SPLIT_RE.search(subject)
    if m:
        old, new = float(m.group(1)), float(m.group(2))
        if new > 0 and old > new:
            found.append(("split", old / new))
    return found


def factors_for_dates(dates: pd.Series, actions: pd.DataFrame) -> np.ndarray:
    """``adj_factor`` for each date given actions (``ex_date``, ``ratio``)."""
    d = pd.to_datetime(dates).to_numpy()
    factor = np.ones(len(d))
    if actions is None or actions.empty:
        return factor
    for ex, r in zip(pd.to_datetime(actions["ex_date"]).to_numpy(), actions["ratio"].to_numpy(float)):
        factor[d < ex] /= r
    return factor


def split_ratio_column(dates: pd.Series, actions: pd.DataFrame) -> np.ndarray:
    out = np.ones(len(dates))
    if actions is None or actions.empty:
        return out
    idx = {pd.Timestamp(x): i for i, x in enumerate(pd.to_datetime(dates))}
    for ex, r in zip(pd.to_datetime(actions["ex_date"]), actions["ratio"].astype(float)):
        if ex in idx:
            out[idx[ex]] *= r
    return out


def adjust_from_bhavcopy(rows: pd.DataFrame, announced: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Build a ``STOCK_COLUMNS`` frame from one symbol's raw bhavcopy rows.

    ``announced`` holds that symbol's NSE split/bonus announcements (``ex_date``,
    ``ratio``); several actions on one ex-date multiply.
    """
    g = rows.sort_values("date").reset_index(drop=True)
    acts = pd.DataFrame(columns=["ex_date", "ratio"])
    if announced is not None and not announced.empty:
        acts = (announced.assign(ex_date=pd.to_datetime(announced["ex_date"]))
                .groupby("ex_date", as_index=False)["ratio"].prod())
        first, last = pd.to_datetime(g["date"]).min(), pd.to_datetime(g["date"]).max()
        acts = acts[(acts["ex_date"] > first) & (acts["ex_date"] <= last)]
    factor = factors_for_dates(g["date"], acts)
    frame = pd.DataFrame({
        "date": pd.to_datetime(g["date"]).dt.normalize(),
        "raw_open": g["open"].astype(float),
        "raw_high": g["high"].astype(float),
        "raw_low": g["low"].astype(float),
        "raw_close": g["close"].astype(float),
        "raw_volume": g["volume"].astype(float),
    })
    frame["adj_factor"] = factor
    for c in ("open", "high", "low", "close"):
        frame[c] = frame[f"raw_{c}"] * factor
    frame["volume"] = frame["raw_volume"] / factor
    frame["split_ratio"] = split_ratio_column(frame["date"], acts)
    frame["source"] = "bhavcopy"
    return frame[STOCK_COLUMNS]


def raw_from_adjusted(adj: pd.DataFrame, split_ratio: pd.Series) -> pd.DataFrame:
    """Rebuild raw prices from split-adjusted OHLCV and the per-row split ratio.

    Yahoo's ``Close`` for NSE is split/bonus adjusted as of the download date,
    so the splits inside the downloaded window (which must end at the latest
    session) are exactly the ones applied.
    """
    out = adj.copy()
    ratios = split_ratio.fillna(1.0).replace(0.0, 1.0).astype(float).to_numpy()
    # product of ratios strictly after each row
    after = np.ones(len(ratios))
    running = 1.0
    for i in range(len(ratios) - 1, -1, -1):
        after[i] = running
        running *= ratios[i]
    factor = 1.0 / after
    out["adj_factor"] = factor
    for c in ("open", "high", "low", "close"):
        out[f"raw_{c}"] = out[c] / factor
    out["raw_volume"] = out["volume"] * factor
    out["split_ratio"] = ratios
    return out
