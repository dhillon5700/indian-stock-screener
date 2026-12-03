"""Live checks against the real sources. Run with: pytest -m live swing/tests/test_live.py"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from swing.common.config import load_config
from swing.data import nse_misc
from swing.data.nse_http import NSEHttp
from swing.data.sources.bhavcopy_source import download_bhavcopy, parse_bhavcopy
from swing.data.sources.yfinance_source import YFinanceSource

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    return load_config(root_dir=tmp_path_factory.mktemp("live"))


@pytest.fixture(scope="module")
def http(cfg):
    return NSEHttp(cfg)


def test_yfinance_reliance_five_years(cfg):
    src = YFinanceSource(cfg)
    end = date.today()
    got = src.fetch_ohlcv(["RELIANCE"], end - timedelta(days=5 * 365 + 30), end)
    df = got["RELIANCE"]
    assert len(df) > 1200
    assert (df["close"] > 0).all() and not df["date"].duplicated().any()
    # RELIANCE had a 1:1 bonus with ex-date 2024-10-28: Yahoo records it as a 2.0 split
    bonus = df.loc[df["date"] == pd.Timestamp("2024-10-28"), "split_ratio"]
    assert not bonus.empty and bonus.iloc[0] == 2.0
    before = df.loc[df["date"] == pd.Timestamp("2024-10-25")].iloc[0]
    assert before["adj_factor"] == 0.5 and before["raw_close"] == pytest.approx(before["close"] * 2)


def test_every_configured_index_source(cfg, http):
    """Yahoo-primary tickers return real history; every nse_name exists in NSE's all-indices file."""
    src = YFinanceSource(cfg)
    specs = cfg["sources"]["indices"]
    end = date.today()
    for name in [n for n in specs if specs[n]["primary"] == "yahoo"]:
        df = src.fetch_index(name, end - timedelta(days=30), end)
        assert len(df) >= 10, f"{name}: only {len(df)} bars from Yahoo"
    d = end
    for _ in range(10):
        d -= timedelta(days=1)
        if d.weekday() >= 5:
            continue
        url, _key = nse_misc.index_close_all_url(cfg, d)
        try:
            df = nse_misc.parse_index_close_all(http.fetch(url))
            break
        except Exception:
            continue
    names = set(df["index_name"])
    missing = [specs[n]["nse_name"] for n in specs if specs[n]["nse_name"] not in names]
    assert not missing, missing


def test_nifty500_list(cfg, http):
    df = nse_misc.fetch_constituents(cfg, http, "nifty500", date.today())
    assert 490 <= len(df) <= 510


def test_recent_bhavcopy_with_delivery(cfg, http):
    d = date.today()
    for _ in range(10):
        d -= timedelta(days=1)
        if d.weekday() >= 5:
            continue
        df = download_bhavcopy(cfg, http, d)
        if df is not None:
            break
    assert df is not None and len(df) > 1500
    assert df["format"].iloc[0] == "full"
    rel = df[df["symbol"] == "RELIANCE"].iloc[0]
    assert 0 < rel["deliv_pct"] <= 100


def test_udiff_and_legacy_formats_live(cfg, http):
    udiff_url = cfg["sources"]["nse"]["urls"]["bhav_udiff"].format(yyyymmdd="20260925")
    legacy_url = cfg["sources"]["nse"]["urls"]["bhav_legacy"].format(yyyy=2020, MON="JAN", dd="02")
    u = parse_bhavcopy(http.fetch(udiff_url), keep_series=["EQ"])
    l = parse_bhavcopy(http.fetch(legacy_url), keep_series=["EQ"])
    assert u["format"].iloc[0] == "udiff" and len(u) > 1500
    assert l["format"].iloc[0] == "legacy" and len(l) > 1400


def test_reference_apis(cfg, http):
    hol = nse_misc.parse_holidays(http.fetch(cfg["sources"]["nse"]["urls"]["holidays"], api=True))
    assert len(hol) >= 10
    ch = nse_misc.fetch_symbol_changes(cfg, http, date.today())
    assert ((ch["old_symbol"] == "TATAMOTORS") & (ch["new_symbol"] == "TMPV")).any()
    fii = nse_misc.parse_fii_dii(http.fetch(cfg["sources"]["nse"]["urls"]["fii_dii"], api=True))
    assert len(fii) >= 2
