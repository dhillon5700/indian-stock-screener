"""Setup detectors. Each takes ``compute_indicators`` output for one stock and returns
a frame of signals (one row per signal day) with a common schema:

``date, setup, level`` (the breakout/trigger level), ``structure_stop`` (the price below
which the pattern is broken: swing low, pullback low, handle low or base low) and
``features`` (a dict of pattern measurements for the ML layer).

Detectors use only rows ``<= t`` for a signal on day ``t`` (tested). Thresholds live
in ``setups.*`` in config.yaml.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from swing.common.config import Config

SIGNAL_COLUMNS = ["date", "setup", "level", "structure_stop", "features"]


def _signals(ind: pd.DataFrame, mask: pd.Series, setup: str, level: pd.Series, stop: pd.Series,
             features: Callable[[int], dict]) -> pd.DataFrame:
    idx = np.flatnonzero(mask.fillna(False).to_numpy())
    rows = [{"date": ind["date"].iloc[i], "setup": setup, "level": float(level.iloc[i]),
             "structure_stop": float(stop.iloc[i]), "features": features(i)} for i in idx]
    return pd.DataFrame(rows, columns=SIGNAL_COLUMNS)


# ---------------------------------------------------------------- 1. breakout
def detect_breakout(ind: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    s = cfg["setups"]["breakout"]
    n = int(s["lookback_high_sessions"])
    level = ind["high"].shift(1).rolling(n, min_periods=n).max()          # prior n-day high, today excluded
    mask = (
        (ind["close"] > level)
        & (ind["volume_ratio"] >= float(s["min_volume_ratio"]))
        & (ind["close_location"] >= float(s["min_close_location"]))
        & (ind["close"] <= level * (1 + float(s["max_extension_above_level"])))
    )
    return _signals(ind, mask, "breakout", level, ind["swing_low"],
                    lambda i: {"extension": float(ind["close"].iloc[i] / level.iloc[i] - 1),
                               "volume_ratio": float(ind["volume_ratio"].iloc[i]),
                               "close_location": float(ind["close_location"].iloc[i])})


# ---------------------------------------------------------------- 2. pullback
def detect_pullback(ind: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Low within ``touch_tolerance`` of the 20/50 EMA on one of the last ``touch_window`` sessions
    (today included), no close more than ``max_close_below_ema`` below it in that window, then a
    bullish candle today closing above the prior day's high, with RSI in band."""
    s = cfg["setups"]["pullback"]
    w = int(s["touch_window_sessions"])
    tol, below = float(s["touch_tolerance"]), float(s["max_close_below_ema"])
    trigger = pd.Series(True, index=ind.index)
    if s["require_bullish_candle"]:
        trigger &= ind["close"] > ind["open"]
    if s["require_close_above_prior_high"]:
        trigger &= ind["close"] > ind["high"].shift(1)
    trigger &= ind["rsi"].between(float(s["rsi_min"]), float(s["rsi_max"]))
    best = pd.Series(np.nan, index=ind.index)                              # EMA period that qualified
    for p in s["ema_periods"]:
        e = ind[f"ema{int(p)}"]
        touched = (ind["low"] <= e * (1 + tol)).astype(float).rolling(w, min_periods=w).max() > 0
        held = (ind["close"] >= e * (1 - below)).astype(float).rolling(w, min_periods=w).min() > 0
        ok = touched & held & e.notna()
        best = best.where(best.notna() | ~ok, float(p))
    mask = trigger & best.notna()
    window_low = ind["low"].rolling(w, min_periods=1).min()
    level = ind["high"].shift(1)
    return _signals(ind, mask, "pullback", level, window_low,
                    lambda i: {"ema": int(best.iloc[i]), "rsi": float(ind["rsi"].iloc[i]),
                               "dist_ema": float(ind["close"].iloc[i] / ind[f"ema{int(best.iloc[i])}"].iloc[i] - 1)})


# ---------------------------------------------------------------- 3. cup and handle
def _cup_handle_at(i: int, h: np.ndarray, l: np.ndarray, v: np.ndarray, c: np.ndarray, s: Config) -> dict | None:
    """Evaluate a cup-and-handle breakout on bar ``i`` using bars ``< i`` for the pattern.

    Shape (rims, cup bottom, depths, handle position) is measured on ``shape_basis`` prices;
    the breakout level is the handle's intraday high and the stop its intraday low.
    """
    wk = int(s["sessions_per_week"])
    hmin, hmax = int(s["handle_min_weeks"]) * wk, int(s["handle_max_weeks"]) * wk
    cmin, cmax = int(s["cup_min_weeks"]) * wk, int(s["cup_max_weeks"]) * wk
    on_close = s["shape_basis"] == "close"
    top, bot = (c, c) if on_close else (h, l)
    p = int(s["pivot_window_sessions"])
    for hl in range(hmin, hmax + 1):                     # handle = bars r+1 .. i-1, right rim at r
        r = i - hl - 1
        if r - cmin < 0:
            break
        rim_r = top[r]
        if top[r + 1:i].size and top[r + 1:i].max() > rim_r:     # the rim must be the top of the handle
            continue
        level = h[r:i].max()                                     # handle high (intraday)
        if not c[i] > level:                                     # breakout close above the handle high
            continue
        handle_low_shape = bot[r + 1:i].min()
        handle_depth = (rim_r - handle_low_shape) / rim_r
        if handle_depth > float(s["handle_max_depth"]):
            continue
        for L in range(r - cmin, max(r - cmax, 0) - 1, -1):     # left rim, nearest first
            rim_l = top[L]
            if rim_l < top[max(L - p, 0):L + p + 1].max():       # left rim must be a local high
                continue
            inner = top[L + 1:r]
            if inner.size and inner.max() > max(rim_l, rim_r):
                continue
            if abs(rim_r / rim_l - 1) > float(s["rim_tolerance"]):
                continue
            seg = bot[L + 1:r]
            if seg.size == 0:
                continue
            b = L + 1 + int(np.argmin(seg))
            bottom = bot[b]
            depth = (rim_l - bottom) / rim_l
            if not (float(s["cup_depth_min"]) <= depth <= float(s["cup_depth_max"])):
                continue
            pos = (b - L) / (r - L)
            excl = float(s["bottom_exclusion_frac"])
            if not (excl <= pos <= 1 - excl):
                continue
            if s["handle_in_upper_half"] and handle_low_shape < bottom + 0.5 * (min(rim_l, rim_r) - bottom):
                continue
            if s["handle_volume_declining"] and not v[r + 1:i].mean() < v[b:r + 1].mean():
                continue
            return {"level": float(level), "stop": float(l[r + 1:i].min()), "cup_len": int(r - L),
                    "cup_depth": float(depth), "handle_len": int(hl), "handle_depth": float(handle_depth),
                    "bottom_pos": float(pos), "rim_diff": float(rim_r / rim_l - 1)}
    return None


def detect_cup_handle(ind: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    s = cfg["setups"]["cup_handle"]
    wk = int(s["sessions_per_week"])
    hmax = int(s["handle_max_weeks"]) * wk
    # cheap prefilter: breakout volume and a close above the high of the last few sessions
    prior_hi = ind["high"].shift(1).rolling(int(s["handle_min_weeks"]) * wk, min_periods=1).max()
    cand = (ind["volume_ratio"] >= float(s["breakout_min_volume_ratio"])) & (ind["close"] > prior_hi)
    h, l, v, c = (ind[k].to_numpy(float) for k in ("high", "low", "volume", "close"))
    rows = []
    for i in np.flatnonzero(cand.fillna(False).to_numpy()):
        if i < int(s["cup_min_weeks"]) * wk + hmax:
            continue
        got = _cup_handle_at(int(i), h, l, v, c, s)
        if got:
            level, stop = got.pop("level"), got.pop("stop")
            got["volume_ratio"] = float(ind["volume_ratio"].iloc[i])
            rows.append({"date": ind["date"].iloc[i], "setup": "cup_handle", "level": level,
                         "structure_stop": stop, "features": got})
    return pd.DataFrame(rows, columns=SIGNAL_COLUMNS)


# ---------------------------------------------------------------- 4. tight base / VCP
def detect_vcp(ind: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Base measured through t-1 (the trigger day must not widen it): short range < ratio x long
    range and < max %, within x% of the 52-week high, volume drying up; trigger = close above
    the prior short-window high."""
    s = cfg["setups"]["vcp"]
    ns, nl = int(s["short_range_sessions"]), int(s["long_range_sessions"])
    h, l, c, v = ind["high"], ind["low"], ind["close"], ind["volume"]
    hi_s = h.rolling(ns, min_periods=ns).max().shift(1)
    lo_s = l.rolling(ns, min_periods=ns).min().shift(1)
    hi_l = h.rolling(nl, min_periods=nl).max().shift(1)
    lo_l = l.rolling(nl, min_periods=nl).min().shift(1)
    ref = c.shift(1)
    r_s, r_l = (hi_s - lo_s) / ref, (hi_l - lo_l) / ref
    dry = v.rolling(ns, min_periods=ns).mean().shift(1) < float(s["volume_dryup_ratio"]) * v.rolling(nl, min_periods=nl).mean().shift(1)
    near_high = ref >= (1 - float(s["max_below_52w_high"])) * ind["high52"].shift(1)
    trig_hi = h.rolling(int(s["trigger_lookback_sessions"]), min_periods=1).max().shift(1)
    mask = ((r_s < float(s["max_range_ratio"]) * r_l) & (r_s < float(s["max_short_range_pct"]))
            & near_high & dry & (c > trig_hi))
    return _signals(ind, mask, "vcp", trig_hi, lo_s,
                    lambda i: {"range_short": float(r_s.iloc[i]), "range_ratio": float(r_s.iloc[i] / r_l.iloc[i]),
                               "volume_ratio": float(ind["volume_ratio"].iloc[i])})


# ---------------------------------------------------------------- 5. 52-week-high breakout
def detect_high52(ind: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    s = cfg["setups"]["high52_breakout"]
    n = int(cfg["indicators"]["high_low_sessions"])
    level = ind["high"].shift(1).rolling(n, min_periods=n).max()
    mask = (ind["close"] > level) & (ind["volume_ratio"] >= float(s["min_volume_ratio"]))
    return _signals(ind, mask, "high52_breakout", level, ind["swing_low"],
                    lambda i: {"volume_ratio": float(ind["volume_ratio"].iloc[i])})


DETECTORS = {
    "breakout": detect_breakout,
    "pullback": detect_pullback,
    "cup_handle": detect_cup_handle,
    "vcp": detect_vcp,
    "high52_breakout": detect_high52,
}


def detect_all(ind: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Every enabled detector over the whole series (trend filter NOT applied here)."""
    frames = [fn(ind, cfg) for name, fn in DETECTORS.items() if cfg["setups"][name]["enabled"]]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=SIGNAL_COLUMNS)
    return pd.concat(frames, ignore_index=True).sort_values(["date", "setup"]).reset_index(drop=True)
