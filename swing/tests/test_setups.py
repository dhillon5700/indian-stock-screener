"""Setup detectors on synthetic price series, one positive and several negatives each,
plus a no-look-ahead proof for the whole detection pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swing.features.indicators import compute_indicators
from swing.scanner.setups import (
    detect_all, detect_breakout, detect_cup_handle, detect_high52, detect_pullback, detect_vcp,
)
from swing.tests.fakes import business_days, index_frame, make_cfg


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)


def build(closes, vols=None, opens=None, highs=None, lows=None, spread=0.005):
    """OHLCV from a close path. Highs/lows default to +-spread around max/min(open, close)."""
    c = np.asarray(closes, float)
    n = len(c)
    o = np.r_[c[0], c[:-1]] if opens is None else np.asarray(opens, float)
    h = np.maximum(o, c) * (1 + spread) if highs is None else np.asarray(highs, float)
    lo = np.minimum(o, c) * (1 - spread) if lows is None else np.asarray(lows, float)
    v = np.full(n, 1e6) if vols is None else np.asarray(vols, float)
    days = business_days("2021-01-04", "2026-12-31")[:n]
    f = pd.DataFrame({"date": days, "open": o, "high": h, "low": lo, "close": c, "volume": v,
                      "raw_open": o, "raw_high": h, "raw_low": lo, "raw_close": c, "raw_volume": v,
                      "adj_factor": 1.0, "split_ratio": 1.0, "source": "nse"})
    return f, index_frame(days)


def ind_of(f, b, cfg):
    return compute_indicators(f, b, cfg)


def last_signal(sig, f):
    return (not sig.empty) and pd.Timestamp(sig["date"].iloc[-1]) == pd.Timestamp(f["date"].iloc[-1])


# ---------------------------------------------------------------- breakout
def _breakout_series(vol_mult=2.0, close_frac=0.9, jump=0.03):
    base = [100 + 0.2 * np.sin(i / 3) for i in range(60)]              # flat base, 20-day high ~100.2
    level = max(base[-20:]) * 1.005
    lo, hi = level * 0.995, level * (1 + jump) * 1.002
    close = lo + close_frac * (hi - lo)
    closes = base + [close]
    vols = [1e6] * 60 + [1e6 * vol_mult]
    highs = list(np.maximum(np.r_[closes[0], closes[:-1]], closes) * 1.005)
    lows = list(np.minimum(np.r_[closes[0], closes[:-1]], closes) * 0.995)
    highs[-1], lows[-1] = hi, lo
    return build(closes, vols, highs=highs, lows=lows)


def test_breakout_positive(cfg):
    f, b = _breakout_series()
    sig = detect_breakout(ind_of(f, b, cfg), cfg)
    assert last_signal(sig, f)
    assert sig["level"].iloc[-1] == pytest.approx(f["high"].iloc[-21:-1].max())


@pytest.mark.parametrize("kw", [{"vol_mult": 1.2}, {"close_frac": 0.3}, {"jump": 0.09}])
def test_breakout_negatives(cfg, kw):
    """low volume / close in bottom of range / more than 5% extended above the level."""
    f, b = _breakout_series(**kw)
    assert not last_signal(detect_breakout(ind_of(f, b, cfg), cfg), f)


# ---------------------------------------------------------------- pullback
def _pullback_series(dip=0.995, rsi_boost=False, bullish=True, close_below=None):
    up = list(100 * np.exp(np.cumsum(np.full(80, 0.004))))            # uptrend
    up += [up[-1] * (1 - 0.006 * k) for k in range(1, 7)]              # pull back towards EMA20
    f, b = build(up)
    ind = compute_indicators(f, b, make_cfg_cached())
    e20 = ind["ema20"].iloc[-1]
    touch_close = close_below if close_below is not None else e20 * 1.004
    closes = up + [touch_close]
    lows_extra = [e20 * dip]
    last_prev_high = max(touch_close, up[-1]) * 1.005
    trigger = last_prev_high * 1.004 if bullish else touch_close * 0.998
    closes = closes + [trigger]
    opens = list(np.r_[closes[0], closes[:-1]])
    opens[-1] = touch_close * (1.001 if bullish else 1.01)
    highs = list(np.maximum(opens, closes) * 1.005)
    lows = list(np.minimum(opens, closes) * 0.995)
    lows[-2] = min(lows[-2], lows_extra[0])
    highs[-2] = last_prev_high
    return build(closes, opens=opens, highs=highs, lows=lows)


_CFG = {}


def make_cfg_cached():
    import tempfile
    from pathlib import Path

    if "c" not in _CFG:
        _CFG["c"] = make_cfg(Path(tempfile.mkdtemp()))
    return _CFG["c"]


def test_pullback_positive(cfg):
    f, b = _pullback_series()
    ind = ind_of(f, b, cfg)
    sig = detect_pullback(ind, cfg)
    assert last_signal(sig, f), ind[["close", "open", "low", "ema20", "rsi"]].tail(3)
    assert sig["features"].iloc[-1]["ema"] == 20


def test_pullback_negatives(cfg):
    f, b = _pullback_series(bullish=False)                    # no bullish close above prior high
    assert not last_signal(detect_pullback(ind_of(f, b, cfg), cfg), f)
    # steady rise that never comes back within 1% of either EMA (only the touch rule can fail:
    # the RSI band is opened up)
    closes = list(100 * np.exp(np.cumsum(np.full(120, 0.004))))
    f, b = build(closes, spread=0.002)
    ind = ind_of(f, b, cfg)
    assert (ind["low"].iloc[-3:] > ind["ema20"].iloc[-3:] * 1.01).all()
    assert not last_signal(detect_pullback(ind, cfg.with_overrides({"setups.pullback.rsi_max": 100})), f)
    f, b = _pullback_series()
    tight = cfg.with_overrides({"setups.pullback.rsi_max": 30})  # RSI out of band
    assert not last_signal(detect_pullback(ind_of(f, b, cfg), tight), f)


def test_pullback_close_too_far_below_ema(cfg):
    base, _ = _pullback_series()
    e20 = compute_indicators(*_pullback_series(), cfg)["ema20"].iloc[-3]
    f, b = _pullback_series(close_below=e20 * 0.95)           # closed 5% below the EMA
    assert not last_signal(detect_pullback(ind_of(f, b, cfg).assign(), cfg.with_overrides(
        {"setups.pullback.ema_periods": [20]})), f)


# ---------------------------------------------------------------- cup and handle
def _cup_series(depth=0.25, cup_len=60, bottom_at=0.5, handle_len=10, handle_depth=0.06,
                handle_vol=0.6, breakout_vol=2.0):
    pre = list(np.linspace(70, 100, 60))                                 # advance into the left rim
    b = int(cup_len * bottom_at)
    down = list(100 - depth * 100 * (1 - np.cos(np.linspace(0, np.pi / 2, b))))
    up = list(100 - depth * 100 * (1 - np.cos(np.linspace(np.pi / 2, 0, cup_len - b))))
    cup = down + up
    rim = 100.5
    handle = list(rim - handle_depth * rim * np.sin(np.linspace(0.3, np.pi - 0.3, handle_len)))
    closes = pre + [100.0] + cup + [rim] + handle + [rim * 1.02]
    n = len(closes)
    vols = np.full(n, 1e6)
    i_rim = len(pre) + 1 + len(cup)
    vols[i_rim - len(up):i_rim + 1] = 1.2e6                             # right side of the cup
    vols[i_rim + 1:n - 1] = 1.2e6 * handle_vol                          # handle volume
    vols[-1] = 1.2e6 * breakout_vol
    highs = np.array(closes) * 1.003
    lows = np.array(closes) * 0.997
    highs[len(pre)] = 100.3                                             # left rim high
    highs[i_rim] = rim                                                  # right rim = handle high
    return build(closes, vols, highs=highs, lows=lows)


def test_cup_handle_positive(cfg):
    f, b = _cup_series()
    sig = detect_cup_handle(ind_of(f, b, cfg), cfg)
    assert last_signal(sig, f)
    feat = sig["features"].iloc[-1]
    assert 0.2 < feat["cup_depth"] < 0.3 and feat["handle_len"] == 10
    assert sig["structure_stop"].iloc[-1] < sig["level"].iloc[-1]


@pytest.mark.parametrize("kw,why", [
    ({"depth": 0.45}, "cup too deep"),
    ({"depth": 0.06}, "cup too shallow"),
    ({"bottom_at": 0.1}, "V/lopsided: bottom in first 25%"),
    ({"cup_len": 20}, "cup shorter than 6 weeks"),
    ({"handle_depth": 0.18}, "handle deeper than 12%"),
    ({"handle_vol": 1.5}, "handle volume not declining"),
    ({"breakout_vol": 1.0}, "no volume on breakout"),
])
def test_cup_handle_negatives(cfg, kw, why):
    f, b = _cup_series(**kw)
    assert not last_signal(detect_cup_handle(ind_of(f, b, cfg), cfg), f), why


def test_cup_handle_spike_rim_rejected_on_close_basis(cfg):
    """Left side closes near 91; one day spikes intraday to 100.3. On closes the rims differ by ~10%
    (rejected); on intraday highs the spike forms a rim matching the right side (accepted)."""
    pre = list(np.linspace(65, 90, 60))
    cup_len, depth = 60, 0.25
    down = list(91 - (91 - 70) * (1 - np.cos(np.linspace(0, np.pi / 2, 30))))
    up = list(70 + (100.0 - 70) * np.sin(np.linspace(0, np.pi / 2, 30)))
    rim = 100.5
    handle = list(rim - 0.05 * rim * np.sin(np.linspace(0.3, np.pi - 0.3, 10)))
    closes = pre + [91.0] + down + up + [rim] + handle + [rim * 1.02]
    n = len(closes)
    highs = np.array(closes) * 1.003
    lows = np.array(closes) * 0.997
    highs[60] = 100.3                                                   # intraday spike on the left rim day
    i_rim = 60 + 1 + len(down) + len(up)
    highs[i_rim] = rim * 1.001
    vols = np.full(n, 1e6)
    vols[i_rim - 30:i_rim + 1] = 1.2e6
    vols[i_rim + 1:n - 1] = 0.7e6
    vols[-1] = 2.5e6
    f, b = build(closes, vols, highs=highs, lows=lows)
    assert not last_signal(detect_cup_handle(ind_of(f, b, cfg), cfg), f)
    intraday = cfg.with_overrides({"setups.cup_handle.shape_basis": "intraday"})
    assert last_signal(detect_cup_handle(ind_of(f, b, intraday), intraday), f)


def test_cup_handle_lower_half_handle_rejected(cfg):
    # 15% cup with a 10% handle: handle low sits in the lower half of the cup
    f, b = _cup_series(depth=0.15, handle_depth=0.10)
    assert not last_signal(detect_cup_handle(ind_of(f, b, cfg), cfg), f)


# ---------------------------------------------------------------- VCP
def _vcp_series(tight=0.015, vol_dry=0.5, trigger=1.01, far_from_high=False):
    rise = list(np.linspace(60, 100, 260))
    wide = [100 * (1 + 0.06 * np.sin(i / 4)) for i in range(40)]         # wide 50-day range
    base_level = 70 if far_from_high else 100
    tightb = [base_level * (1 + tight * np.sin(i)) for i in range(10)]
    closes = rise + wide + tightb
    closes.append(max(tightb) * 1.002 * trigger)
    n = len(closes)
    vols = np.full(n, 1e6)
    vols[-11:-1] = 1e6 * vol_dry
    vols[-1] = 2e6
    return build(closes, vols, spread=0.003)


def test_vcp_positive(cfg):
    f, b = _vcp_series()
    sig = detect_vcp(ind_of(f, b, cfg), cfg)
    assert last_signal(sig, f)
    assert sig["features"].iloc[-1]["range_short"] < 0.08


@pytest.mark.parametrize("kw", [{"tight": 0.05}, {"vol_dry": 1.2}, {"trigger": 0.99}, {"far_from_high": True}])
def test_vcp_negatives(cfg, kw):
    """base not tight / volume not drying up / no break of the 10-day high / >10% below 52w high"""
    f, b = _vcp_series(**kw)
    assert not last_signal(detect_vcp(ind_of(f, b, cfg), cfg), f)


# ---------------------------------------------------------------- 52-week-high breakout
def test_high52_breakout(cfg):
    closes = list(np.linspace(100, 90, 260)) + [101.0]
    vols = [1e6] * 260 + [2e6]
    f, b = build(closes, vols)
    assert last_signal(detect_high52(ind_of(f, b, cfg), cfg), f)
    f, b = build(closes[:-1] + [99.0], vols)
    assert not last_signal(detect_high52(ind_of(f, b, cfg), cfg), f)


# ---------------------------------------------------------------- no look-ahead
def test_no_lookahead_in_detection(cfg):
    """Signals up to day t are identical whether the detector sees data after t or not."""
    rng = np.random.default_rng(11)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0015, 0.02, 700)))
    vols = rng.integers(5e5, 3e6, 700).astype(float)
    f, b = build(closes, vols, spread=0.01)
    all_on = cfg.with_overrides({"setups.high52_breakout.enabled": True})
    full = detect_all(ind_of(f, b, all_on), all_on)
    assert len(full) > 20                                               # enough signals to be meaningful
    for cut in (300, 450, 600, 699):
        part = detect_all(ind_of(f.iloc[: cut + 1], b.iloc[: cut + 1], all_on), all_on)
        a = full[full["date"] <= f["date"].iloc[cut]].reset_index(drop=True)
        pd.testing.assert_frame_equal(a.drop(columns="features"), part.drop(columns="features"))
        assert list(a["features"]) == list(part["features"])
