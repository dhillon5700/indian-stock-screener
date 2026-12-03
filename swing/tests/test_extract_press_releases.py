"""Press-release extractor used to build the index change log."""
from __future__ import annotations

from pathlib import Path

import pytest

from swing.data.reference.extract_press_releases import apply_overrides, net_reversals, parse_release

RELEASE = """PRESS RELEASE
Mumbai, July 02, 2020
A. Replacement on account of proposed voluntary delisting of Vedanta Ltd.:
The changes shall become effective from July 31, 2020 (close of
July 30, 2020).
1) NIFTY 50
The following company is being excluded:
Sr. No. Company Name Symbol
1 Vedanta Ltd. VEDL
The following company is being included:
Sr. No. Company Name Symbol
1 HDFC Life Insurance Company Ltd. HDFCLIFE
The above replacements will also be applicable to NIFTY50 Equal Weight Index.
2) NIFTY Alpha 50
The following company is being excluded:
Sr. No. Company Name Symbol
1 Vedanta Ltd. VEDL
B. Replacements on account of semi-annual review:
a) Nifty 500
The following companies are being excluded:
Sr. No. Company Name Symbol
1 Johnson Controls - Hitachi Air Conditioning India
16 JCHAC
Ltd.
2 Gujarat Narmada Valley Fertilizers and
Chemicals Ltd. GNFC
The following company is being included:
Sr. No. Company Name Symbol
1 Mahindra & Mahindra Ltd. M&M
These changes shall become effective from September 25, 2020 (close of September 24, 2020).
"""


def test_parse_release_dates_per_part_headings_and_wrapped_rows():
    dates, rows, problems = parse_release(RELEASE)
    assert problems == []
    got = {(r["index_name"], r["action"], r["symbol"], r["effective_date"]) for r in rows}
    assert got == {
        ("nifty50", "remove", "VEDL", "2020-07-31"),
        ("nifty50", "add", "HDFCLIFE", "2020-07-31"),
        ("nifty500", "remove", "JCHAC", "2020-09-25"),     # lone-symbol row (name wrapped)
        ("nifty500", "remove", "GNFC", "2020-09-25"),      # name wrapped onto next line
        ("nifty500", "add", "M&M", "2020-09-25"),          # date stated after the tables
    }                                                      # "NIFTY Alpha 50" is not a target index


def test_reversals_net_out_and_duplicates_collapse():
    rows = [
        {"effective_date": "2020-03-27", "index_name": "nifty500", "action": "remove", "symbol": "X", "note": "a"},
        {"effective_date": "2020-03-27", "index_name": "nifty500", "action": "add", "symbol": "X", "note": "b"},
        {"effective_date": "2020-03-27", "index_name": "nifty500", "action": "add", "symbol": "Y", "note": "c"},
        {"effective_date": "2020-03-27", "index_name": "nifty500", "action": "add", "symbol": "Y", "note": "d"},
    ]
    kept, notes = net_reversals(rows)
    assert [r["symbol"] for r in kept] == ["Y"] and len(notes) == 2


def test_overrides_drop_add_and_fail_when_unmatched(tmp_path):
    rows = [{"effective_date": "2020-03-27", "index_name": "nifty500", "action": "add", "symbol": "X", "note": ""}]
    ovr = tmp_path / "o.csv"
    ovr.write_text("op,effective_date,index_name,action,symbol,new_effective_date,reason\n"
                   "drop,2020-03-27,*,*,*,,void\nadd,2024-08-30,nifty500,remove,Z,,dvr\n")
    kept, _ = apply_overrides(rows, Path(ovr))
    assert [(r["symbol"], r["action"]) for r in kept] == [("Z", "remove")]
    ovr.write_text("op,effective_date,index_name,action,symbol,new_effective_date,reason\n"
                   "drop,1999-01-01,*,*,*,,nothing\n")
    with pytest.raises(ValueError):
        apply_overrides(rows, Path(ovr))
