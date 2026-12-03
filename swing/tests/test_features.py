"""ML features: no feature uses data after the signal date; no outcome fields leak in."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swing.models.features import FORBIDDEN, FeatureInputs, build_features
from swing.tests.fakes import business_days, make_cfg

DAYS = business_days("2021-01-01", "2023-12-29")
SYMS = [f"S{i}" for i in range(12)]


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)


def _inputs(seed=0) -> FeatureInputs:
    rng = np.random.default_rng(seed)
    closes = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, (len(DAYS), len(SYMS))), axis=0)),
                          index=DAYS, columns=SYMS)
    member = pd.DataFrame(True, index=DAYS, columns=SYMS)
    member.loc[DAYS[400]:, "S11"] = False
    cap = pd.DataFrame("smallcap", index=DAYS, columns=SYMS, dtype=object)
    cap.loc[:, "S0"] = "nifty50"
    idx = {n: pd.Series(1000 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(DAYS)))), index=DAYS)
           for n in ("nifty50", "nifty500", "nifty_it", "india_vix")}
    deliv = pd.DataFrame(rng.uniform(20, 80, (len(DAYS), len(SYMS))), index=DAYS, columns=SYMS)
    return FeatureInputs(closes, member, cap, idx, deliv, {"Information Technology": "nifty_it"})


def _signals(inp: FeatureInputs) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for i in range(80):
        d = DAYS[260 + 6 * i]
        s = SYMS[i % len(SYMS)]
        c = float(inp.closes.at[d, s])
        rows.append({"date": d, "symbol": s, "setup": ["breakout", "pullback", "vcp"][i % 3],
                     "sector": "Information Technology" if i % 2 else "Healthcare", "close": c,
                     "ema20": c * 0.97, "ema50": c * 0.95, "sma50": c * 0.95, "sma150": c * 0.9, "sma200": c * 0.85,
                     "rsi": 55.0, "volume_ratio": 1.6, "range_ratio": 0.4, "rs_m3": 0.1, "rs_m6": 0.2, "rs_rank": 70.0,
                     "pct_from_high52": -0.05, "atr": c * 0.03, "avg_turnover_cr": 40.0, "fno_ban": False,
                     "sessions_to_results": np.nan if i % 4 else 7.0, "features": {"extension": 0.02}})
    return pd.DataFrame(rows)


def _cut(inp: FeatureInputs, d) -> FeatureInputs:
    return FeatureInputs(inp.closes.loc[:d], inp.member.loc[:d], inp.cap_bucket.loc[:d],
                         {k: v.loc[:d] for k, v in inp.indices.items()}, inp.delivery.loc[:d], inp.sector_index)


@pytest.mark.parametrize("cut_i", [300, 450, 700])
def test_features_do_not_use_data_after_the_signal_date(cfg, cut_i):
    inp = _inputs()
    sig = _signals(inp)
    full = build_features(sig, inp, cfg)
    d = DAYS[cut_i]
    early = sig["date"] <= d
    # change everything after d: prices, membership, delivery, indices
    fut = FeatureInputs(inp.closes.copy(), inp.member.copy(), inp.cap_bucket.copy(),
                        {k: v.copy() for k, v in inp.indices.items()}, inp.delivery.copy(), inp.sector_index)
    after = fut.closes.index > d
    fut.closes.loc[after] *= 3.0
    fut.member.loc[after] = False
    fut.delivery.loc[after] = 1.0
    for v in fut.indices.values():
        v.loc[v.index > d] *= 0.2
    a = full[early.to_numpy()].reset_index(drop=True)
    b = build_features(sig[early], fut, cfg).reset_index(drop=True)
    c = build_features(sig[early], _cut(inp, d), cfg).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(a, c)


def test_no_outcome_or_entry_day_fields_in_features(cfg):
    inp = _inputs()
    sig = _signals(inp).assign(label=1, r_net=2.0, mfe_atr=3.0, risk_pct=0.05, entry_date=DAYS[500])
    f = build_features(sig, inp, cfg)
    assert not (set(f.columns) & FORBIDDEN)
    assert "label" not in f.columns and "risk_pct" not in f.columns


def test_market_breadth_and_point_in_time_cap(cfg):
    inp = _inputs()
    f = build_features(_signals(inp), inp, cfg)
    assert f["breadth_above_sma200"].between(0, 1).all()
    assert set(f["cap_bucket"]) <= {"nifty50", "smallcap"}
    assert (f.loc[_signals(inp)["symbol"] == "S0", "cap_bucket"] == "nifty50").all()
    assert f["results_unknown"].sum() == 60 and f.loc[f["results_unknown"] == 0, "sessions_to_results"].eq(7).all()
