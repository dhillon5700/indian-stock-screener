"""Technical indicators for one stock, computed only from data up to each day.

Every column at row ``t`` depends on rows ``<= t`` only: rolling windows end at
``t``, EMAs/Wilder averages are recursive, and "prior" quantities (prior 20-day
high, prior average volume) are shifted by one session. ``tests/test_indicators.py``
proves this by recomputing on data truncated at ``t``.

Prices are split/bonus adjusted; rupee filters use ``raw_close`` (as traded that day).
Turnover is identical in adjusted and raw terms (``close * volume``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from swing.common.config import Config

CRORE = 1e7


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def wilder(s: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing (alpha = 1/n), the RSI/ATR convention."""
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    gain = wilder(d.clip(lower=0), n)
    loss = wilder((-d).clip(lower=0), n)
    rs = gain / loss
    out = 100 - 100 / (1 + rs)
    return out.where(loss > 0, 100.0).where(gain.notna())


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int) -> pd.Series:
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    tr.iloc[0] = high.iloc[0] - low.iloc[0]
    return wilder(tr, n)


def compute_indicators(frame: pd.DataFrame, bench: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Indicators for one stock frame (``STOCK_COLUMNS``) against a benchmark index frame.

    Returns a frame indexed 0..n-1 with ``date`` plus the original OHLCV columns and
    every indicator column used by the trend filter and setup detectors.
    """
    ic = cfg["indicators"]
    f = frame.sort_values("date").reset_index(drop=True).copy()
    f["date"] = pd.to_datetime(f["date"])
    o, h, l, c, v = (f[k].astype(float) for k in ("open", "high", "low", "close", "volume"))

    for n in ic["ema_periods"]:
        f[f"ema{n}"] = ema(c, int(n))
    for n in ic["sma_periods"]:
        f[f"sma{n}"] = c.rolling(int(n), min_periods=int(n)).mean()
    f["rsi"] = rsi(c, int(ic["rsi_period"]))
    f["atr"] = atr(h, l, c, int(ic["atr_period"]))

    nv = int(ic["avg_volume_sessions"])
    f["avg_vol"] = v.rolling(nv, min_periods=nv).mean()
    f["avg_vol_prior"] = v.shift(1).rolling(nv, min_periods=nv).mean()
    f["volume_ratio"] = v / f["avg_vol_prior"]
    nt = int(ic["avg_turnover_sessions"])
    f["turnover"] = c * v                                        # == raw_close * raw_volume
    f["avg_turnover_cr"] = f["turnover"].rolling(nt, min_periods=nt).mean() / CRORE

    nh = int(ic["high_low_sessions"])
    f["high52"] = h.rolling(nh, min_periods=nh).max()
    f["low52"] = l.rolling(nh, min_periods=nh).min()
    f["pct_from_high52"] = c / f["high52"] - 1
    f["pct_above_low52"] = c / f["low52"] - 1

    rng = (h - l).replace(0, np.nan)
    f["close_location"] = ((c - l) / rng).fillna(1.0)          # a zero-range day counts as a top close

    rc = ic["range_contraction"]
    for key in ("short_sessions", "long_sessions"):
        n = int(rc[key])
        hh = h.rolling(n, min_periods=n).max()
        ll = l.rolling(n, min_periods=n).min()
        f[f"range{n}"] = (hh - ll) / c
    f["range_ratio"] = f[f"range{int(rc['short_sessions'])}"] / f[f"range{int(rc['long_sessions'])}"]

    f["swing_low"] = l.rolling(int(ic["swing_low_lookback_sessions"]), min_periods=1).min()

    # relative strength vs the benchmark: (1 + r_stock) / (1 + r_bench) - 1 over each lookback
    b = bench.assign(date=pd.to_datetime(bench["date"])).set_index("date")["close"].sort_index()
    bc = b.reindex(f["date"], method="ffill").to_numpy()        # last benchmark close on or before each day
    bc = pd.Series(bc, index=f.index)
    for key, n in ic["rs_lookback_sessions"].items():
        n = int(n)
        f[f"rs_{key}"] = (c / c.shift(n)) / (bc / bc.shift(n)) - 1
    w = ic["rs_rank_weights"]
    f["rs_score"] = sum(float(w[k]) * f[f"rs_{k}"] for k in w)
    return f
