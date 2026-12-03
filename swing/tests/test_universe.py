"""Point-in-time membership: no look-ahead into index adds, removed stocks kept."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from swing.data.universe import (
    ChangeLogError, build_membership, load_change_log, make_canonicalizer, members_on, survivorship_status,
    universe_on,
)
from swing.tests.fakes import make_cfg

WINDOW = date(2020, 1, 1)
INDICES = ["nifty500", "nifty50", "niftynext50", "niftymidcap150", "niftysmallcap250"]


def _log(tmp_path, rows):
    cfg = make_cfg(tmp_path, change_log_rows=rows)
    return cfg, load_change_log(cfg.path("paths.index_changes_csv"), INDICES)


def test_no_stock_before_its_add_date_and_removed_stock_kept(tmp_path):
    cfg, log = _log(tmp_path, [
        "2023-03-31,nifty500,add,NEWCO,",
        "2023-03-31,nifty500,remove,OLDCO,",
        "2021-09-30,nifty500,add,OLDCO,",
    ])
    canon = make_canonicalizer(pd.DataFrame(columns=["old_symbol", "new_symbol", "change_date"]))
    m = build_membership({"nifty500": ["AAA", "NEWCO"]}, log, WINDOW, canon)
    assert "NEWCO" not in members_on(m, "nifty500", date(2023, 3, 30))
    assert "NEWCO" in members_on(m, "nifty500", date(2023, 3, 31))
    assert "OLDCO" not in members_on(m, "nifty500", date(2021, 9, 29))
    assert "OLDCO" in members_on(m, "nifty500", date(2022, 6, 1))
    assert "OLDCO" not in members_on(m, "nifty500", date(2023, 3, 31))    # [start, end)
    assert "AAA" in members_on(m, "nifty500", date(2020, 1, 1))
    aaa = m[m["symbol"] == "AAA"].iloc[0]
    assert aaa["start_before_window"] == 1


def test_readded_stock_has_two_intervals(tmp_path):
    cfg, log = _log(tmp_path, [
        "2024-03-28,nifty500,add,BOUNCE,",
        "2022-09-30,nifty500,remove,BOUNCE,",
    ])
    canon = make_canonicalizer(None)
    m = build_membership({"nifty500": ["BOUNCE"]}, log, WINDOW, canon)
    assert len(m[m["symbol"] == "BOUNCE"]) == 2
    assert "BOUNCE" in members_on(m, "nifty500", date(2021, 1, 1))
    assert "BOUNCE" not in members_on(m, "nifty500", date(2023, 1, 1))
    assert "BOUNCE" in members_on(m, "nifty500", date(2024, 6, 1))


def test_renamed_symbols_are_canonicalised(tmp_path):
    cfg, log = _log(tmp_path, ["2021-06-30,nifty500,add,ZOMATO,IPO add"])
    changes = pd.DataFrame({"old_symbol": ["ZOMATO", "TELCO", "TATAMOTORS"],
                            "new_symbol": ["ETERNAL", "TATAMOTORS", "TMPV"],
                            "change_date": [date(2025, 4, 9), date(2003, 12, 26), date(2025, 10, 24)]})
    canon = make_canonicalizer(changes)
    assert canon("TELCO", date(2000, 1, 1)) == "TMPV"                     # chain followed
    assert canon("TATAMOTORS", date(2026, 1, 1)) == "TATAMOTORS"          # a later reuse is not merged
    m = build_membership({"nifty500": ["ETERNAL"]}, log, WINDOW, canon)
    assert "ETERNAL" not in members_on(m, "nifty500", date(2021, 6, 29))
    assert "ETERNAL" in members_on(m, "nifty500", date(2021, 6, 30))


def test_inconsistent_change_log_fails_loudly(tmp_path):
    cfg, log = _log(tmp_path, ["2023-03-31,nifty500,add,NOTAMEMBER,"])
    with pytest.raises(ChangeLogError):
        build_membership({"nifty500": ["AAA"]}, log, WINDOW, make_canonicalizer(None))
    with pytest.raises(ChangeLogError):
        _log(tmp_path / "b", ["2023-31-03,nifty500,add,X,"])
    with pytest.raises(ChangeLogError):
        _log(tmp_path / "c", ["2023-03-31,nifty9000,add,X,"])


def test_cap_bucket_priority_and_sector(tmp_path):
    cfg = make_cfg(tmp_path)
    canon = make_canonicalizer(None)
    empty = pd.DataFrame(columns=["effective_date", "index_name", "action", "symbol", "note"])
    m = build_membership({"nifty500": ["BIG", "MID", "SMALL", "ODD"], "nifty50": ["BIG"],
                          "niftymidcap150": ["MID", "BIG"], "niftysmallcap250": ["SMALL"]}, empty, WINDOW, canon)
    meta = pd.DataFrame({"symbol": ["BIG", "MID"], "company_name": ["Big", "Mid"], "industry": ["Power", None]})
    u = universe_on(m, meta, date(2024, 1, 1), cfg).set_index("symbol")
    assert u.loc["BIG", "cap_bucket"] == "nifty50"                        # 50 beats midcap
    assert u.loc["MID", "cap_bucket"] == "midcap"
    assert u.loc["SMALL", "cap_bucket"] == "smallcap"
    assert u.loc["ODD", "cap_bucket"] == "other"
    assert u.loc["BIG", "sector"] == "Power" and u.loc["ODD", "sector"] == "Unknown"


def test_survivorship_warning_until_audited(tmp_path):
    cfg = make_cfg(tmp_path)
    assert survivorship_status(cfg, None)["warning"]
    ok = cfg.with_overrides({"universe.change_log_audited_from": "2019-01-01"})
    assert survivorship_status(ok, None)["warning"] is None


def test_batch_not_yet_in_current_list_is_applied_forward(tmp_path):
    cfg, log = _log(tmp_path, [
        "2026-09-30,nifty500,add,NEWBIE,",
        "2026-09-30,nifty500,remove,LEAVER,",
        "2026-03-31,nifty500,add,LEAVER,",
    ])
    canon = make_canonicalizer(None)
    # list fetched just before the review took effect: still shows LEAVER, not NEWBIE
    m = build_membership({"nifty500": ["AAA", "LEAVER"]}, log, WINDOW, canon, current_as_of=date(2026, 9, 30))
    assert members_on(m, "nifty500", date(2026, 9, 29)) == {"AAA", "LEAVER"}
    assert members_on(m, "nifty500", date(2026, 9, 30)) == {"AAA", "NEWBIE"}
    assert "LEAVER" not in members_on(m, "nifty500", date(2026, 3, 30))
    # a list fetched after the change gives the same answer
    m2 = build_membership({"nifty500": ["AAA", "NEWBIE"]}, log, WINDOW, canon, current_as_of=date(2026, 10, 1))
    for d in (date(2026, 3, 30), date(2026, 9, 29), date(2026, 9, 30)):
        assert members_on(m, "nifty500", d) == members_on(m2, "nifty500", d)



def test_membership_mask_includes_open_ended_intervals():
    from swing.data.universe import membership_mask

    m = pd.DataFrame({"index_name": ["nifty500", "nifty500"], "symbol": ["CUR", "OLD"],
                      "start_date": ["2020-01-01", "2020-01-01"], "end_date": [np.nan, "2021-01-01"]})
    dates = pd.bdate_range("2020-06-01", "2021-06-01")
    mask = membership_mask(m, "nifty500", dates, ["CUR", "OLD", "NEVER"])
    assert mask["CUR"].all()                                             # NaN end = still a member
    assert mask.loc[:"2020-12-31", "OLD"].all() and not mask.loc["2021-01-01":, "OLD"].any()
    assert not mask["NEVER"].any()
