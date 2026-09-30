"""Bhavcopy (all three formats) and NSE reference-data parsers."""
from __future__ import annotations

import io
import json
from datetime import date

import pandas as pd
import pytest

from swing.data import nse_misc
from swing.data.sources.bhavcopy_source import BhavcopyFormatError, detect_format, parse_bhavcopy
from swing.tests.fakes import (
    bhav_full_csv, bhav_legacy_zip, bhav_udiff_zip, constituents_csv, holidays_json, symbolchange_csv,
)

D = date(2024, 7, 3)
ROWS = [
    {"symbol": "RELIANCE", "open": 100.0, "high": 105.0, "low": 99.0, "close": 104.0, "prev_close": 101.0,
     "volume": 1000, "deliv_qty": 600, "deliv_pct": 60.0},
    {"symbol": "M&M", "open": 50.0, "high": 51.0, "low": 49.0, "close": 50.5, "prev_close": 50.0, "volume": 500},
    {"symbol": "JUNKBOND", "series": "N1", "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "prev_close": 1.0,
     "volume": 5},
]


@pytest.mark.parametrize("builder,fmt", [(bhav_full_csv, "full"), (bhav_udiff_zip, "udiff"), (bhav_legacy_zip, "legacy")])
def test_each_bhavcopy_format_parses_to_same_schema(builder, fmt):
    df = parse_bhavcopy(builder(D, ROWS), keep_series=["EQ", "BE", "BZ"])
    assert set(df["format"]) == {fmt}
    assert list(df["symbol"]) == ["RELIANCE", "M&M"]          # N1 series and GB bond dropped
    r = df[df["symbol"] == "RELIANCE"].iloc[0]
    assert r["date"] == pd.Timestamp(D)
    assert (r["open"], r["high"], r["low"], r["close"], r["prev_close"]) == (100, 105, 99, 104, 101)
    assert r["volume"] == 1000
    assert r["turnover"] == pytest.approx(104 * 1000, rel=1e-3)


def test_full_format_carries_delivery_and_handles_dash():
    df = parse_bhavcopy(bhav_full_csv(D, ROWS), keep_series=["EQ"])
    rel = df[df["symbol"] == "RELIANCE"].iloc[0]
    mm = df[df["symbol"] == "M&M"].iloc[0]
    assert rel["deliv_qty"] == 600 and rel["deliv_pct"] == 60.0
    assert pd.isna(mm["deliv_pct"])                              # " -" -> NaN, not a crash


def test_real_full_format_header_with_spaces():
    content = (b"SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, "
               b"AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\n"
               b"360ONE, EQ, 25-Sep-2026, 1080.80, 1080.00, 1087.90, 1062.30, 1073.00, 1073.00, 1073.39, "
               b"738050, 7922.18, 36597, 438430, 59.40\n")
    df = parse_bhavcopy(content)
    assert df.iloc[0]["symbol"] == "360ONE" and df.iloc[0]["deliv_pct"] == 59.40
    assert df.iloc[0]["turnover"] == pytest.approx(7922.18e5)


def test_unknown_bhavcopy_format_fails_loudly():
    with pytest.raises(BhavcopyFormatError):
        parse_bhavcopy(b"A,B,C\n1,2,3\n")
    with pytest.raises(BhavcopyFormatError):
        detect_format(["SYMBOL", "CLOSE"])


def test_constituents_parser_and_bad_header():
    df = nse_misc.parse_constituents(constituents_csv(["INFY", "TCS"]))
    assert list(df.columns) == ["company_name", "industry", "symbol", "series", "isin"]
    assert df["symbol"].tolist() == ["INFY", "TCS"]
    with pytest.raises(nse_misc.NSEFormatError):
        nse_misc.parse_constituents(b"Name,Ticker\nx,y\n")


def test_symbol_change_parser_real_layout():
    content = symbolchange_csv([("ETERNAL LIMITED", "ZOMATO", "ETERNAL", "09-APR-2025"),
                                ("Tata Motors Limited", "TELCO", "TATAMOTORS", "26-DEC-2003"),
                                ("Tata Motors Passenger Vehicles Limited", "TATAMOTORS", "TMPV", "24-OCT-2025")])
    df = nse_misc.parse_symbol_changes(content)
    assert len(df) == 3
    row = df[df["old_symbol"] == "ZOMATO"].iloc[0]
    assert row["new_symbol"] == "ETERNAL" and row["change_date"] == date(2025, 4, 9)


def test_symbol_change_parser_rejects_garbage_dates():
    bad = ("\n".join(f"Co {i},OLD{i},NEW{i},notadate" for i in range(20)) + "\n").encode()
    with pytest.raises(nse_misc.NSEFormatError):
        nse_misc.parse_symbol_changes(bad)


def test_fno_ban_parser():
    d, syms = nse_misc.parse_fno_ban(b"Securities in Ban For Trade Date 25-SEP-2026:\n1,KAYNES\n2,SAIL\n")
    assert d == date(2026, 9, 25) and syms == ["KAYNES", "SAIL"]
    d, syms = nse_misc.parse_fno_ban(b"Securities in Ban For Trade Date 02-JAN-2020: \n")
    assert d == date(2020, 1, 2) and syms == []
    with pytest.raises(nse_misc.NSEFormatError):
        nse_misc.parse_fno_ban(b"<html>error</html>")


def test_holiday_parser():
    df = nse_misc.parse_holidays(holidays_json(["2026-01-26", "2026-03-03"]))
    assert df["date"].tolist() == [date(2026, 1, 26), date(2026, 3, 3)]
    with pytest.raises(nse_misc.NSEFormatError):
        nse_misc.parse_holidays(b'{"FO": []}')
    with pytest.raises(nse_misc.NSEFormatError):
        nse_misc.parse_holidays(b"<html>")


def test_board_meeting_parser_keeps_results_with_announcement_time():
    data = [
        {"bm_symbol": "INFY", "bm_date": "16-Oct-2026", "bm_purpose": "Financial Results",
         "bm_desc": "To consider financial results", "bm_timestamp": "01-Oct-2026 17:21:45"},
        {"bm_symbol": "BAJAJHLDNG", "bm_date": "15-Sep-2026", "bm_purpose": "Board Meeting Intimation",
         "bm_desc": "to consider Dividend.", "bm_timestamp": "08-Sep-2026 17:21:45"},
        {"bm_symbol": "TCS", "bm_date": "09-Oct-2026", "bm_purpose": "Board Meeting Intimation",
         "bm_desc": "to consider and approve the Financial Results for Q2", "bm_timestamp": None},
    ]
    df = nse_misc.parse_board_meetings(json.dumps(data).encode(), ["financial result"])
    assert df["symbol"].tolist() == ["INFY", "TCS"]
    assert df.iloc[0]["announced_at"] == "2026-10-01T17:21:45"
    assert pd.isna(df.iloc[1]["announced_at"])
    with pytest.raises(nse_misc.NSEFormatError):
        nse_misc.parse_board_meetings(b'[{"symbol": "X"}]', ["financial result"])


def test_corporate_action_parser_excludes_preference_bonus():
    data = [
        {"symbol": "ABC", "subject": "Bonus 1:1", "exDate": "03-Aug-2026"},
        {"symbol": "DEF", "subject": "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Re 1/- Per Share",
         "exDate": "04-Aug-2026"},
        {"symbol": "GHI", "subject": "Scheme Of Arrangement - Bonus Ncrps 4:1", "exDate": "05-Aug-2026"},
        {"symbol": "JKL", "subject": "Dividend - Rs 3 Per Share", "exDate": "06-Aug-2026"},
        {"symbol": "MNO", "subject": "Bonus 2:1", "exDate": "-"},
        {"symbol": "TMPV", "subject": "Demerger", "exDate": "14-Oct-2025"},
        {"symbol": "AJANTPHARM", "subject": "Bonus- 1:2", "exDate": "22-Jun-2022"},
        {"symbol": "BSOFT", "subject": "Composite Scheme Of Arrangement", "exDate": "24-Jan-2019"},
        {"symbol": "IDEA", "subject": "Rights 87:38 @ Premium Of Rs 2.50 Per Share", "exDate": "29-Mar-2019"},
    ]
    df = nse_misc.parse_corporate_actions(json.dumps(data).encode(), ["ncrps", "preference"])
    got = {(r.symbol, r.kind, None if pd.isna(r.ratio) else r.ratio) for r in df.itertuples()}
    assert got == {("ABC", "bonus", 2.0), ("DEF", "split", 10.0), ("TMPV", "demerger", None),
                   ("AJANTPHARM", "bonus", 1.5), ("BSOFT", "arrangement", None), ("IDEA", "rights", None)}


def test_fii_dii_parser():
    content = (b'[{"buyValue":"46261.11","category":"DII **","date":"29-Sep-2026","netValue":"6952.71",'
               b'"sellValue":"39308.4"},{"buyValue":"22472.7","category":"FII/FPI","date":"29-Sep-2026",'
               b'"netValue":"-9980.22","sellValue":"32452.92"}]')
    df = nse_misc.parse_fii_dii(content)
    assert df["category"].tolist() == ["DII", "FII/FPI"]
    assert df.iloc[1]["net_value"] == pytest.approx(-9980.22)


def test_index_close_all_parser():
    from swing.tests.fakes import index_close_all_csv

    df = nse_misc.parse_index_close_all(index_close_all_csv(date(2026, 9, 25), {"Nifty Auto": 26967.9}))
    auto = df[df["index_name"] == "Nifty Auto"].iloc[0]
    assert auto["date"] == pd.Timestamp("2026-09-25") and auto["close"] == 26967.9 and auto["pe"] == 20.1
    vix = df[df["index_name"] == "India VIX"].iloc[0]
    assert vix["close"] == 12.5 and pd.isna(vix["open"])                   # "-" -> NaN
    with pytest.raises(nse_misc.NSEFormatError):
        nse_misc.parse_index_close_all(b"Index,Date\nx,y\n")


def test_full_format_served_as_excel(tmp_path):
    df = pd.read_csv(io.BytesIO(bhav_full_csv(D, ROWS)), dtype=str)
    df.columns = [c if i == 0 else " " + c.strip() for i, c in enumerate(df.columns)]   # NSE's leading spaces
    p = tmp_path / "b.xlsx"
    df.to_excel(p, index=False)
    got = parse_bhavcopy(p.read_bytes(), keep_series=["EQ"])
    assert got["symbol"].tolist() == ["RELIANCE", "M&M"] and got.iloc[0]["deliv_pct"] == 60.0
    assert got.iloc[0]["date"] == pd.Timestamp(D)
