"""Indicators: values on hand-checkable series, and no look-ahead."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swing.features.indicators import atr, compute_indicators, ema, rsi
from swing.scanner.trend import trend_filter
from swing.tests.fakes import business_days, index_frame, make_cfg, stock_frame, synthetic_adjusted


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)


def _series(n=400, seed=5, drift=0.001):
    days = business_days("2022-01-03", "2024-12-31")[:n]
    return stock_frame(synthetic_adjusted(days, 100.0, seed=seed, drift=drift), source="nse"), index_frame(days)


def test_ema_sma_rsi_atr_known_values():
    s = pd.Series([1.0, 2, 3, 4, 5, 6])
    e = ema(s, 3)
    assert np.isnan(e.iloc[1]) and e.iloc[2] == pytest.approx(2.25) and e.iloc[5] == pytest.approx(5.03125)
    up = pd.Series(np.arange(1.0, 30.0))
    assert rsi(up, 14).iloc[-1] == 100.0                       # only gains
    alt = pd.Series([10.0, 11] * 20)
    assert rsi(alt, 14).iloc[-1] == pytest.approx(50.0, abs=5)
    h, l, c = pd.Series([11.0] * 20), pd.Series([9.0] * 20), pd.Series([10.0] * 20)
    assert atr(h, l, c, 14).iloc[-1] == pytest.approx(2.0)


def test_indicator_columns_and_turnover_in_crore(cfg):
    f, b = _series()
    ind = compute_indicators(f, b, cfg)
    for col in ("ema20", "ema50", "sma50", "sma150", "sma200", "rsi", "atr", "avg_vol_prior", "volume_ratio",
                "avg_turnover_cr", "high52", "low52", "rs_m3", "rs_m6", "rs_score", "range_ratio", "close_location"):
        assert col in ind.columns
    assert ind["sma200"].iloc[198] != ind["sma200"].iloc[198]   # NaN before 200 sessions
    assert ind["avg_turnover_cr"].iloc[-1] == pytest.approx((f["close"] * f["volume"]).tail(20).mean() / 1e7)
    # volume ratio uses the PRIOR 20 sessions only
    assert ind["volume_ratio"].iloc[-1] == pytest.approx(f["volume"].iloc[-1] / f["volume"].iloc[-21:-1].mean())


def test_relative_strength_against_benchmark(cfg):
    f, b = _series()
    b = b.copy()
    b["close"] = f["close"].to_numpy() / 1.1                    # benchmark moves exactly like the stock
    ind = compute_indicators(f, b, cfg)
    assert ind["rs_m3"].dropna().abs().max() < 1e-9


@pytest.mark.parametrize("cut", [260, 300, 350, 399])
def test_no_lookahead_in_indicators(cfg, cut):
    """Every indicator at day t is identical whether or not later data exists."""
    f, b = _series()
    full = compute_indicators(f, b, cfg)
    trunc = compute_indicators(f.iloc[: cut + 1], b.iloc[: cut + 1], cfg)
    cols = [c for c in trunc.columns if c not in ("source",) and trunc[c].dtype.kind in "fb"]
    pd.testing.assert_frame_equal(full.loc[:cut, cols].reset_index(drop=True), trunc[cols].reset_index(drop=True),
                                  check_exact=False, rtol=1e-12)
    pd.testing.assert_frame_equal(trend_filter(full, cfg).loc[:cut].reset_index(drop=True),
                                  trend_filter(trunc, cfg).reset_index(drop=True))


def test_trend_filter_rules(cfg):
    f, b = _series(drift=0.002)                                 # steady uptrend
    f["volume"] = 5e6
    f["raw_volume"] = f["volume"] / f["adj_factor"]
    ind = compute_indicators(f, b, cfg)
    tf = trend_filter(ind, cfg)
    assert tf["trend_pass"].iloc[-1], tf.iloc[-1].to_dict()
    low_price = ind.copy()
    low_price["raw_close"] = 40.0                                # raw (as traded) price below Rs 50
    assert not trend_filter(low_price, cfg)["min_price"].iloc[-1]
    thin = ind.copy()
    thin["avg_turnover_cr"] = 5.0
    assert not trend_filter(thin, cfg)["min_turnover"].iloc[-1]
    down, _ = _series(drift=-0.002)
    assert not trend_filter(compute_indicators(down, b, cfg), cfg)["trend_pass"].iloc[-1]
    assert not tf["trend_pass"].iloc[150]                        # SMA200 not available yet -> fails
