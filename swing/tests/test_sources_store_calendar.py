"""yfinance normalisation, store merges, trading calendar."""
from __future__ import annotations

from datetime import date, datetime, time

import numpy as np
import pandas as pd
import pytest

from swing.common.timeutil import IST
from swing.data.calendar import TradingCalendar
from swing.data.nse_http import NotFound, SourceError
from swing.data.sources.base import STOCK_COLUMNS
from swing.data.sources.yfinance_source import YFinanceSource, normalize_yahoo_frame
from swing.data.store import Store, merge_frames
from swing.tests.fakes import (
    FakeTransport, business_days, fake_http, make_cfg, stock_frame, synthetic_adjusted, yahoo_frame,
)


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)


# ---------------------------------------------------------------- yfinance
def test_normalize_yahoo_frame_rebuilds_raw_from_splits():
    adj = synthetic_adjusted(business_days("2024-01-01", "2024-01-31"), 50.0)
    yf = yahoo_frame(adj, splits={"2024-01-15": 2.0})
    out = normalize_yahoo_frame(yf)
    assert list(out.columns) == STOCK_COLUMNS
    assert out["date"].dt.tz is None and out["date"].is_monotonic_increasing
    before = out["date"] < pd.Timestamp("2024-01-15")
    assert np.allclose(out.loc[before, "adj_factor"], 0.5) and np.allclose(out.loc[~before, "adj_factor"], 1.0)
    np.testing.assert_allclose(out["raw_close"], out["close"] / out["adj_factor"])
    np.testing.assert_allclose(out["close"] * out["volume"], out["raw_close"] * out["raw_volume"])
    # Adj Close (dividend adjusted) is ignored
    np.testing.assert_allclose(out["close"], adj["close"])


def test_normalize_drops_all_nan_rows_and_duplicates():
    adj = synthetic_adjusted(business_days("2024-01-01", "2024-01-10"))
    yf = yahoo_frame(adj)
    yf.iloc[2, :5] = np.nan
    yf = pd.concat([yf, yf.iloc[[-1]]])
    out = normalize_yahoo_frame(yf)
    assert len(out) == len(adj) - 1 and not out["date"].duplicated().any()


@pytest.mark.parametrize("layout", ["ticker_first", "price_first"])
def test_yfinance_source_handles_multiindex_layouts(cfg, layout):
    a = yahoo_frame(synthetic_adjusted(business_days("2024-01-01", "2024-01-10"), seed=1))
    b = yahoo_frame(synthetic_adjusted(business_days("2024-01-01", "2024-01-10"), seed=2))
    raw = pd.concat({"AAA.NS": a, "BBB.NS": b}, axis=1)
    if layout == "price_first":
        raw = raw.swaplevel(0, 1, axis=1)
    calls = []

    def downloader(**kw):
        calls.append(kw)
        return raw

    src = YFinanceSource(cfg, downloader=downloader, sleep=lambda s: None)
    got = src.fetch_ohlcv(["AAA", "BBB", "GONE"], date(2024, 1, 1), date(2024, 1, 10))
    assert set(got) == {"AAA", "BBB"}
    assert calls[0]["auto_adjust"] is False and calls[0]["actions"] is True
    assert calls[0]["end"] == "2024-01-11"                       # yfinance end is exclusive


def test_yfinance_source_retries_then_raises_when_down(cfg):
    n = {"calls": 0}

    def downloader(**kw):
        n["calls"] += 1
        raise ConnectionError("down")

    src = YFinanceSource(cfg, downloader=downloader, sleep=lambda s: None)
    with pytest.raises(SourceError):
        src.fetch_ohlcv(["AAA"], date(2024, 1, 1), date(2024, 1, 5))
    assert n["calls"] == int(cfg["sources"]["yfinance"]["max_retries"]) + 1


# ---------------------------------------------------------------- store
def test_merge_is_idempotent_and_new_row_wins():
    old = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-02"]), "close": [1.0, 2.0]})
    new = pd.DataFrame({"date": pd.to_datetime(["2024-01-02", "2024-01-03"]), "close": [2.5, 3.0]})
    m1 = merge_frames(old, new, ["date"])
    m2 = merge_frames(m1, new, ["date"])
    assert m1["close"].tolist() == [1.0, 2.5, 3.0]
    pd.testing.assert_frame_equal(m1, m2)


def test_store_roundtrip_url_encoded_names(cfg):
    store = Store(cfg)
    f = stock_frame(synthetic_adjusted(business_days("2024-01-01", "2024-01-10")))
    store.merge_stock("M&M", f)
    store.merge_stock("M&M", f)
    assert (store.ohlcv_dir / "M%26M.parquet").exists()
    assert store.stock_symbols() == ["M&M"]
    back = store.read_stock("M&M")
    assert len(back) == len(f)
    assert not list(store.ohlcv_dir.glob("*.tmp"))              # atomic write leaves no temp files


def test_store_bhavcopy_per_year_merge(cfg):
    store = Store(cfg)
    rows = pd.DataFrame({"date": pd.to_datetime(["2023-12-29", "2024-01-01", "2024-01-01"]),
                         "symbol": ["A", "A", "B"], "series": ["EQ"] * 3, "close": [1.0, 2.0, 3.0]})
    store.append_bhavcopy(rows)
    store.append_bhavcopy(rows.assign(close=[1.0, 2.2, 3.0]))
    assert sorted(p.name for p in store.bhav_dir.glob("*.parquet")) == ["2023.parquet", "2024.parquet"]
    got = store.read_bhavcopy(["A"], date(2024, 1, 1), date(2024, 1, 31))
    assert got["close"].tolist() == [2.2]


# ---------------------------------------------------------------- nse http
def test_nse_http_caches_and_404(cfg):
    t = FakeTransport({"https://x/a.csv": (200, b"hello")})
    http = fake_http(cfg, t)
    assert http.fetch("https://x/a.csv", cache_key="k/a.csv") == b"hello"
    assert http.fetch("https://x/a.csv", cache_key="k/a.csv") == b"hello"
    assert t.count("a.csv") == 1                                 # second read served from raw cache
    with pytest.raises(NotFound):
        http.fetch("https://x/missing.csv")


def test_nse_http_warms_up_cookies_for_api(cfg):
    t = FakeTransport({"https://www.nseindia.com/": (200, b"<html>"), "https://www.nseindia.com/api/x": (200, b"[]")})
    http = fake_http(cfg, t)
    http.fetch("https://www.nseindia.com/api/x", api=True)
    assert t.requests == ["https://www.nseindia.com/", "https://www.nseindia.com/api/x"]


# ---------------------------------------------------------------- calendar
def _cal(holidays=()):
    sessions = [d.date() for d in business_days("2024-01-01", "2024-03-29", holidays=("2024-01-26",))]
    sessions.append(date(2024, 3, 3))                            # a Sunday special session (e.g. Muhurat)
    return TradingCalendar(sessions, holidays, time(16, 30))


def test_calendar_history_uses_known_sessions():
    cal = _cal()
    assert not cal.is_trading_day(date(2024, 1, 26))
    assert cal.is_trading_day(date(2024, 3, 3))
    assert cal.previous_session(date(2024, 1, 29)) == date(2024, 1, 25)


def test_calendar_future_uses_weekdays_minus_holidays():
    cal = _cal(holidays=[date(2024, 4, 11)])
    assert cal.is_trading_day(date(2024, 4, 10))
    assert not cal.is_trading_day(date(2024, 4, 11))
    assert not cal.is_trading_day(date(2024, 4, 13))            # Saturday
    assert cal.sessions_between(date(2024, 4, 10), date(2024, 4, 15)) == [date(2024, 4, 10), date(2024, 4, 12), date(2024, 4, 15)]


def test_latest_completed_session_respects_1630_rule():
    cal = _cal()
    wed = date(2024, 4, 10)
    assert cal.latest_completed_session(datetime(2024, 4, 10, 15, 0, tzinfo=IST)) == date(2024, 4, 9)
    assert cal.latest_completed_session(datetime(2024, 4, 10, 16, 30, tzinfo=IST)) == wed
    assert cal.latest_completed_session(datetime(2024, 4, 13, 10, 0, tzinfo=IST)) == date(2024, 4, 12)


def test_yfinance_empty_result_is_not_an_outage(cfg):
    src = YFinanceSource(cfg, downloader=lambda **kw: pd.DataFrame(), sleep=lambda s: None)
    assert src.fetch_ohlcv(["DELISTED"], date(2024, 1, 1), date(2024, 1, 5)) == {}
