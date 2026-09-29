"""Split/bonus inference, parsing and adjustment."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swing.data.corporate_actions import (
    adjust_from_bhavcopy, gap_candidates, parse_action_subject, raw_from_adjusted, snap_ratio,
)
from swing.tests.fakes import make_cfg


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)


def _bhav_rows_with_bonus(ex_idx: int = 5) -> pd.DataFrame:
    """Raw bhavcopy rows around a 1:1 bonus, as NSE really prints them: the price halves on
    the ex-date and PREV_CLOSE is NOT adjusted (verified in all three live formats)."""
    dates = pd.bdate_range("2024-03-01", periods=10)
    raw_close = np.array([100, 101, 102, 101, 103, 52, 53, 52.5, 54, 55], dtype=float)
    raw_open = np.r_[raw_close[0], raw_close[:-1]]
    raw_open[ex_idx] = 51.8
    raw_vol = np.array([1000] * 5 + [2000] * 5, dtype=float)
    prev = np.r_[np.nan, raw_close[:-1]]
    return pd.DataFrame({"date": dates, "symbol": "ABC", "series": "EQ", "open": raw_open,
                         "high": np.maximum(raw_open, raw_close) * 1.01, "low": np.minimum(raw_open, raw_close) * 0.99,
                         "close": raw_close, "prev_close": prev, "volume": raw_vol})


ANNOUNCED = pd.DataFrame({"symbol": ["ABC"], "ex_date": ["2024-03-08"], "ratio": [2.0]})


def test_snap_ratio():
    assert snap_ratio(2.004, 10, 0.015) == 2.0
    assert snap_ratio(1.5049, 10, 0.015) == 1.5
    assert snap_ratio(1.0, 10, 0.015) == 1.0
    assert snap_ratio(float("nan"), 10, 0.015) is None


def test_gap_candidate_found_but_ordinary_moves_ignored(cfg):
    got = gap_candidates(_bhav_rows_with_bonus(), cfg)
    assert len(got) == 1 and got.iloc[0]["ex_date"] == pd.Timestamp("2024-03-08") and got.iloc[0]["ratio"] == 2.0
    rows = _bhav_rows_with_bonus()
    rows.loc[5:, ["open", "high", "low", "close"]] *= 1.6                 # a -20% day: not split-like
    assert gap_candidates(rows, cfg).empty


def test_adjustment_from_announcement_removes_fake_crash_and_preserves_turnover():
    frame = adjust_from_bhavcopy(_bhav_rows_with_bonus(), ANNOUNCED)
    moves = frame["close"].pct_change().abs().dropna()
    assert moves.max() < 0.05                              # no fake -50% on the ex-date
    np.testing.assert_allclose(frame["close"] * frame["volume"], frame["raw_close"] * frame["raw_volume"])
    np.testing.assert_allclose(frame["close"], frame["raw_close"] * frame["adj_factor"])
    assert frame["adj_factor"].iloc[:5].eq(0.5).all() and frame["adj_factor"].iloc[5:].eq(1.0).all()
    assert frame.loc[5, "split_ratio"] == 2.0 and frame["split_ratio"].drop(5).eq(1.0).all()


def test_no_announcement_means_no_adjustment():
    frame = adjust_from_bhavcopy(_bhav_rows_with_bonus(), None)
    assert frame["adj_factor"].eq(1.0).all()
    assert frame["close"].pct_change().abs().max() > 0.4       # left visible for the quality report


def test_parse_action_subjects():
    assert parse_action_subject("Bonus 1:1") == [("bonus", 2.0)]
    assert parse_action_subject("Bonus 1:2") == [("bonus", 1.5)]
    assert parse_action_subject("Bonus 3:2") == [("bonus", 2.5)]
    assert parse_action_subject(
        "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share") == [("split", 5.0)]
    assert parse_action_subject(
        "Face Value Split (Sub-Division) - From Rs 2/- Per Share To Re 1/- Per Share") == [("split", 2.0)]
    assert parse_action_subject("Dividend - Rs 3 Per Share") == []


def test_raw_from_adjusted_rebuilds_prices():
    adj = pd.DataFrame({"date": pd.bdate_range("2024-01-01", periods=4),
                        "open": [50.0, 51, 52, 53], "high": [51.0, 52, 53, 54], "low": [49.0, 50, 51, 52],
                        "close": [50.0, 51, 52, 53], "volume": [2000.0, 2000, 1000, 1000]})
    out = raw_from_adjusted(adj, pd.Series([1.0, 1.0, 2.0, 1.0]))   # 2:1 split ex on row 2
    assert out["raw_close"].tolist() == [100.0, 102.0, 52.0, 53.0]
    assert out["raw_volume"].tolist() == [1000.0, 1000.0, 1000.0, 1000.0]
    np.testing.assert_allclose(out["close"] * out["volume"], out["raw_close"] * out["raw_volume"])
