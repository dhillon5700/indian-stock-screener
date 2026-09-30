"""Each data-quality check flags what it should (and fixes nothing)."""
from __future__ import annotations

from datetime import date, time

import pandas as pd
import pytest

from swing.data.calendar import TradingCalendar
from swing.data.quality import (
    check_frame, check_missing_sessions, check_stale, crosscheck_actions, crosscheck_bhavcopy, crosscheck_yahoo,
)
from swing.tests.fakes import business_days, make_cfg, stock_frame, synthetic_adjusted


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)


def _frame(start="2024-01-01", end="2024-03-29", splits=None, source="yfinance"):
    return stock_frame(synthetic_adjusted(business_days(start, end)), splits, source=source)


def _checks(issues):
    return {(i["check_name"], i["severity"]) for i in issues}


def test_clean_frame_has_no_issues(cfg):
    assert check_frame("AAA", _frame(), cfg) == []


def test_duplicate_and_impossible_ohlc_are_errors(cfg):
    f = _frame()
    f = pd.concat([f, f.iloc[[3]]], ignore_index=True)
    f.loc[5, "high"] = f.loc[5, "low"] * 0.9
    got = _checks(check_frame("AAA", f, cfg))
    assert ("duplicate_date", "error") in got and ("impossible_ohlc", "error") in got


def test_zero_volume_is_info(cfg):
    f = _frame()
    f.loc[[4, 9], "volume"] = 0
    issues = check_frame("AAA", f, cfg)
    assert _checks(issues) == {("zero_volume", "info")} and "2 zero-volume" in issues[0]["detail"]


def test_jump_without_action_is_warning_with_action_is_error(cfg):
    f = _frame()
    f.loc[20:, ["open", "high", "low", "close"]] *= 0.5            # unexplained -50%
    assert _checks(check_frame("AAA", f, cfg)) == {("large_move", "warn")}
    ex = f.loc[20, "date"]
    assert _checks(check_frame("AAA", f, cfg, {str(ex.date()): 2.0})) == {("jump_on_action_date", "error")}
    f.loc[20, "split_ratio"] = 2.0                                  # Yahoo knew of the split but prices not adjusted
    assert _checks(check_frame("AAA", f, cfg)) == {("jump_on_action_date", "error")}


def test_genuine_circuit_move_on_ex_date_is_only_a_warning(cfg):
    f = _frame(splits={"2024-02-01": 4.0})
    i = int(f.index[f["date"] == pd.Timestamp("2024-02-01")][0])
    f.loc[i:, ["open", "high", "low", "close"]] *= 1.2          # correctly adjusted, then +20% (CGCL 2024-03-05)
    assert _checks(check_frame("AAA", f, cfg)) == {("large_move", "warn")}


def test_move_on_demerger_date_is_info(cfg):
    f = _frame()
    f.loc[20:, ["open", "high", "low", "close"]] *= 0.6
    ex = str(f.loc[20, "date"].date())
    assert _checks(check_frame("AAA", f, cfg, None, {ex: "demerger"})) == {("event_move", "info")}


def test_missing_sessions_inside_membership_window(cfg):
    days = business_days("2024-01-01", "2024-03-29")
    cal = TradingCalendar([d.date() for d in days], [], time(16, 30))
    f = _frame().drop(index=range(10, 20)).reset_index(drop=True)
    intervals = pd.DataFrame({"start_date": [date(2024, 1, 1)], "end_date": [None], "start_before_window": [0]})
    issues = check_missing_sessions("AAA", f, intervals, cal, date(2024, 1, 1), date(2024, 3, 29), cfg)
    assert _checks(issues) == {("missing_sessions", "warn")} and issues[0]["detail"].startswith("10/")
    # outside the membership window nothing is expected
    intervals = pd.DataFrame({"start_date": [date(2024, 2, 1)], "end_date": [None], "start_before_window": [0]})
    assert check_missing_sessions("AAA", f, intervals, cal, date(2024, 1, 1), date(2024, 3, 29), cfg) == []


def test_stale_current_member(cfg):
    days = business_days("2024-01-01", "2024-03-29")
    cal = TradingCalendar([d.date() for d in days], [], time(16, 30))
    f = _frame(end="2024-03-20")
    assert _checks(check_stale("AAA", f, cal, date(2024, 3, 29), cfg)) == {("stale", "warn")}
    assert check_stale("AAA", _frame(), cal, date(2024, 3, 29), cfg) == []


def test_crosscheck_against_bhavcopy(cfg):
    f = _frame(end="2024-01-10")
    bhav = pd.DataFrame({"date": f["date"], "symbol": "AAA", "series": "EQ", "close": f["raw_close"],
                         "volume": f["raw_volume"]})
    assert crosscheck_bhavcopy("AAA", f, bhav, cfg) == []
    bhav.loc[2, "close"] *= 1.02
    bhav.loc[3, "volume"] *= 2
    assert _checks(crosscheck_bhavcopy("AAA", f, bhav, cfg)) == {("crosscheck_close", "warn"), ("crosscheck_volume", "warn")}


def test_announced_action_missing_from_yahoo_is_flagged(cfg):
    f = _frame(splits={"2024-02-01": 2.0})
    ann = pd.DataFrame({"symbol": ["AAA", "AAA"], "ex_date": ["2024-02-01", "2024-03-01"], "ratio": [2.0, 1.5]})
    issues = crosscheck_actions({"AAA": f}, ann, pd.DataFrame(), cfg)
    assert len(issues) == 1 and issues[0]["date"] == "2024-03-01" and issues[0]["check_name"] == "action_mismatch_source"


def test_bhavcopy_built_gap_without_announcement_is_flagged(cfg):
    f = _frame(source="bhavcopy")
    f.loc[30:, ["raw_open", "raw_high", "raw_low", "raw_close"]] /= 2.0      # unadjusted 1:1 bonus
    f.loc[30, "raw_open"] = f.loc[29, "raw_close"] / 2.0
    issues = crosscheck_actions({"OLD": f}, pd.DataFrame(columns=["symbol", "ex_date", "ratio"]), pd.DataFrame(), cfg)
    assert _checks(issues) == {("possible_unrecorded_action", "warn")}
    ann = pd.DataFrame({"symbol": ["OLD"], "ex_date": [f.loc[30, "date"]], "ratio": [2.0]})
    assert crosscheck_actions({"OLD": f}, ann, pd.DataFrame(), cfg) == []


def test_yahoo_disagreement_recent_is_warning_old_is_info(cfg):
    nse = _frame(source="nse")
    y = nse.copy()
    y.loc[:9, "close"] *= 1.3            # old stretch where Yahoo is off (e.g. unadjusted)
    got = crosscheck_yahoo("AAA", nse, y, date(2024, 3, 1), cfg)
    assert _checks(got) == {("yahoo_disagrees", "info")}
    y.loc[len(y) - 2, "close"] *= 0.9    # and a recent disagreement
    assert _checks(crosscheck_yahoo("AAA", nse, y, date(2024, 3, 1), cfg)) == {
        ("yahoo_disagrees", "info"), ("yahoo_disagrees_recent", "warn")}
