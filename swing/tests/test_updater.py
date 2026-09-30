"""End-to-end updater behaviour against a fake market (no network)."""
from __future__ import annotations

import json
from datetime import date, datetime
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from swing.common.timeutil import IST
from swing.data.store import Store
from swing.data.update import Updater, UpdateOptions
from swing.tests.fakes import (
    FakeStockSource, FakeTransport, bhav_full_csv, business_days, constituents_csv, fake_http, holidays_json,
    index_close_all_csv, index_frame, make_cfg, stock_frame, symbolchange_csv, synthetic_adjusted,
)

START = "2024-01-01"
HOLIDAY = "2024-01-26"


class World:
    """A tiny market: AAA and BBB are current Nifty 500 members; OLDCO was removed on
    2024-03-01 and delisted (Yahoo does not have it, bhavcopy does, with a 1:1 bonus)."""

    def __init__(self, end: str = "2024-06-28") -> None:
        self.days = business_days(START, "2024-07-31", holidays=(HOLIDAY,))
        self.adj = {s: synthetic_adjusted(self.days, 100.0 + 50 * i, seed=i) for i, s in enumerate(["AAA", "BBB", "OLDCO"])}
        self.splits: dict[str, dict[str, float]] = {"AAA": {}, "BBB": {}, "OLDCO": {"2024-02-01": 2.0}}
        self.adj["OLDCO"] = self.adj["OLDCO"][self.adj["OLDCO"]["date"] < "2024-03-01"].reset_index(drop=True)
        self.missing_bhav: set[str] = set()
        self.api_status = 200
        self.set_end(end)

    def set_end(self, end: str) -> None:
        self.end = pd.Timestamp(end)

    def add_split(self, sym: str, ex: str, ratio: float) -> None:
        """After a split the traded price level drops by ``ratio`` and Yahoo re-adjusts
        every earlier bar, so the whole adjusted series is rescaled (bars already stored
        by an earlier run keep the old scale — which is what the updater must detect)."""
        a = self.adj[sym]
        a[["open", "high", "low", "close"]] /= ratio
        a["volume"] *= ratio
        self.splits[sym][ex] = ratio

    def frame(self, sym: str) -> pd.DataFrame:
        a = self.adj[sym]
        return stock_frame(a[a["date"] <= self.end], self.splits[sym])

    def yahoo(self) -> FakeStockSource:
        idx = index_frame(self.days)
        return FakeStockSource(
            {s: self.frame(s) for s in ("AAA", "BBB")},
            {"nifty50": idx[idx["date"] <= self.end], "india_vix": idx[idx["date"] <= self.end]},
        )

    # ---- NSE
    def bhav_rows(self, d: date) -> list[dict]:
        rows = []
        for s in ("AAA", "BBB", "OLDCO"):
            f = stock_frame(self.adj[s], self.splits[s])            # raw prices as printed
            i = np.flatnonzero(f["date"].dt.date == d)
            if not len(i):
                continue
            i = int(i[0])
            prev = f["raw_close"].iloc[i - 1] if i > 0 else f["raw_close"].iloc[i]   # NSE: never adjusted
            rows.append({"symbol": s, "open": f["raw_open"].iloc[i], "high": f["raw_high"].iloc[i],
                         "low": f["raw_low"].iloc[i], "close": f["raw_close"].iloc[i], "prev_close": prev,
                         "volume": f["raw_volume"].iloc[i], "deliv_qty": 10, "deliv_pct": 50.0})
        return rows

    def handler(self, url: str) -> Optional[tuple[int, bytes]]:
        if url == "https://www.nseindia.com/":
            return 200, b"<html>"
        if "holiday-master" in url:
            return (self.api_status, holidays_json([HOLIDAY, "2024-08-15"])) if self.api_status == 200 else (500, b"")
        if "ind_nifty500list" in url:
            return 200, constituents_csv(["AAA", "BBB"])
        if "ind_nifty50list" in url:
            return 200, constituents_csv(["AAA"])
        if "list.csv" in url and "/indices/" in url:
            return 200, constituents_csv(["BBB"])
        if "symbolchange" in url:
            return 200, symbolchange_csv([("Old Co", "OLDCOX", "OLDCO", "01-JAN-2010")])
        if "sec_bhavdata_full_" in url:
            d = datetime.strptime(url.split("sec_bhavdata_full_")[1][:8], "%d%m%Y").date()
            if str(d) in self.missing_bhav or pd.Timestamp(d) > self.end or not self.bhav_rows(d):
                return 404, b""
            return 200, bhav_full_csv(d, self.bhav_rows(d))
        if "ind_close_all_" in url:
            d = datetime.strptime(url.split("ind_close_all_")[1][:8], "%d%m%Y").date()
            if str(d) in self.missing_bhav or pd.Timestamp(d) > self.end or not self.bhav_rows(d):
                return 404, b""
            nifty = index_frame(self.days)
            c = float(nifty.loc[nifty["date"] == pd.Timestamp(d), "close"].iloc[0])
            return 200, index_close_all_csv(d, {"Nifty 50": c, "Nifty Auto": 20000.0 + d.day})
        if "fo_secban" in url:
            d = datetime.strptime(url.split("fo_secban_")[1][:8], "%d%m%Y").date()
            return 200, f"Securities in Ban For Trade Date {d:%d-%b-%Y}:\n1,BBB\n".upper().encode()
        if "corporates-corporateActions" in url:
            frm = datetime.strptime(url.split("from_date=")[1][:10], "%d-%m-%Y").date()
            to = datetime.strptime(url.split("to_date=")[1][:10], "%d-%m-%Y").date()
            ann = [{"symbol": s, "subject": "Bonus 1:1", "exDate": pd.Timestamp(d).strftime("%d-%b-%Y")}
                   for s, sp in self.splits.items() for d in sp if frm <= pd.Timestamp(d).date() <= to]
            return 200, json.dumps(ann).encode()
        if "/api/" in url:
            return 200, b"[]"
        return None


def _updater(tmp_path, world: World, src: Optional[FakeStockSource] = None, primary: str = "yfinance", **overrides):
    """Updater over the fake market. Most tests exercise the Yahoo-primary mode (the original
    design); ``primary="nse"`` exercises NSE-primary mode."""
    cfg = make_cfg(tmp_path, overrides={"history.start_date": START, "update.bhavcopy_recent_sessions": 10,
                                        "sources.primary_ohlcv": primary, **overrides},
                   change_log_rows=["2024-03-01,nifty500,remove,OLDCO,removed + delisted"])
    store = Store(cfg)
    t = FakeTransport(handler=world.handler)
    src = src or world.yahoo()
    return Updater(cfg, store, fake_http(cfg, t), src, src), store, t, src


def _now(d: str, hhmm: str = "17:00") -> datetime:
    return datetime.fromisoformat(f"{d}T{hhmm}").replace(tzinfo=IST)


def test_first_run_full_then_only_missing_days(tmp_path):
    w = World()
    up, store, t, src = _updater(tmp_path, w)
    s1 = up.run(UpdateOptions(now=_now("2024-06-28")))
    assert s1["status"] == "ok", s1["failures"]
    assert s1["latest_session"] == "2024-06-28"
    assert {c[1] for c in src.calls} == {date(2024, 1, 1)}               # full history on first run
    assert store.last_stock_date("AAA") == pd.Timestamp("2024-06-28")
    assert set(store.stock_symbols()) >= {"AAA", "BBB"}
    auto = store.read_index("nifty_auto")                                # NSE-primary sector index
    assert (auto["source"] == "nse").all() and len(auto) == 10          # recent sessions only (no backfill)
    assert s1["steps"]["indices"]["detail"]["dropped"] == ["nifty500", "nifty_bank", "nifty_it", "nifty_pharma"]
    q = store.query("SELECT symbol FROM data_quality_issues WHERE check_name='index_crosscheck'")
    assert q["symbol"].tolist() == ["india_vix"]     # fake Yahoo VIX != NSE VIX is caught; Nifty 50 matches

    # same day again: nothing to fetch
    src.calls.clear()
    up.run(UpdateOptions(now=_now("2024-06-28", "20:00")))
    assert src.calls == []

    # next session: only the overlap day + the new day
    w.set_end("2024-07-01")
    src2 = w.yahoo()
    up.stocks = up.indices = src2
    s3 = up.run(UpdateOptions(now=_now("2024-07-01")))
    assert s3["status"] == "ok", s3["failures"]
    assert src2.calls == [(("AAA", "BBB"), date(2024, 6, 28), date(2024, 7, 1))]
    aaa = store.read_stock("AAA")
    assert aaa["date"].max() == pd.Timestamp("2024-07-01") and not aaa["date"].duplicated().any()


def test_new_split_triggers_full_redownload(tmp_path):
    w = World()
    up, store, t, src = _updater(tmp_path, w)
    up.run(UpdateOptions(now=_now("2024-06-28")))
    w.add_split("AAA", "2024-07-01", 2.0)
    w.set_end("2024-07-01")
    src2 = w.yahoo()
    up.stocks = up.indices = src2
    s = up.run(UpdateOptions(now=_now("2024-07-01")))
    assert s["steps"]["stocks"]["detail"]["full_refetch"] == ["AAA"]
    assert (("AAA",), date(2024, 1, 1), date(2024, 7, 1)) in src2.calls
    aaa = store.read_stock("AAA")
    assert aaa["close"].pct_change().abs().max() < 0.2                # re-adjusted, no fake crash
    assert aaa.loc[aaa["date"] < "2024-07-01", "adj_factor"].eq(0.5).all()
    np.testing.assert_allclose(aaa["close"], aaa["raw_close"] * aaa["adj_factor"])


def test_removed_delisted_stock_is_built_from_bhavcopy(tmp_path):
    w = World()
    up, store, t, src = _updater(tmp_path, w)
    s = up.run(UpdateOptions(now=_now("2024-06-28"), bhavcopy_full=True))
    assert s["status"] == "ok", s["failures"]
    assert "OLDCO" in s["steps"]["stocks"]["detail"]["not_on_yahoo"]
    assert s["steps"]["bhavcopy_histories"]["detail"]["built"] == ["OLDCO"]
    old = store.read_stock("OLDCO")
    assert (old["source"] == "bhavcopy").all()
    assert old["date"].max() < pd.Timestamp("2024-03-01")
    assert old["close"].pct_change().abs().max() < 0.2                # bonus adjusted from PREV_CLOSE
    assert old.loc[old["date"] == "2024-02-01", "split_ratio"].iloc[0] == 2.0
    m = store.query("SELECT * FROM universe_membership WHERE symbol='OLDCO'")
    assert len(m) == 1 and m["end_date"].iloc[0] == "2024-03-01"


def test_one_failing_source_does_not_abort_the_run(tmp_path):
    w = World()
    w.api_status = 500
    up, store, t, src = _updater(tmp_path, w)
    src.fail = False
    s = up.run(UpdateOptions(now=_now("2024-06-28")))
    assert s["status"] == "partial"
    assert [f["step"] for f in s["failures"]] == ["holidays"]
    assert s["steps"]["stocks"]["status"] == "ok" and s["steps"]["quality"]["status"] == "ok"
    logged = store.query("SELECT status, failures_json FROM update_log")
    assert logged["status"].iloc[0] == "partial" and "holidays" in logged["failures_json"].iloc[0]

    # yfinance down: stocks step fails, the rest still runs; symbols are NOT switched to bhavcopy
    w.api_status = 200
    w.set_end("2024-07-01")
    down = w.yahoo()
    down.fail = True
    up.stocks = down
    s2 = up.run(UpdateOptions(now=_now("2024-07-01")))
    assert [f["step"] for f in s2["failures"]] == ["stocks"]
    assert s2["steps"]["bhavcopy"]["status"] == "ok"
    assert (store.read_stock("AAA")["source"] == "yfinance").all()


def test_1630_rule_never_stores_partial_bar(tmp_path):
    w = World()
    up, store, t, src = _updater(tmp_path, w)
    s = up.run(UpdateOptions(now=_now("2024-06-28", "15:10")))
    assert s["latest_session"] == "2024-06-27"
    assert store.last_stock_date("AAA") == pd.Timestamp("2024-06-27")
    assert store.read_index("nifty50")["date"].max() == pd.Timestamp("2024-06-27")


def test_bhavcopy_holidays_recorded_and_never_rerequested(tmp_path):
    w = World()
    w.missing_bhav = {"2024-06-20", "2024-06-27"}
    up, store, t, src = _updater(tmp_path, w)
    s = up.run(UpdateOptions(now=_now("2024-06-28")))
    det = s["steps"]["bhavcopy"]["detail"]
    assert det["holidays_found"] == ["2024-06-20"]                 # older than 3 days -> holiday
    assert det["not_yet_published"] == ["2024-06-27"]              # too recent to call a holiday
    n_0620 = t.count("sec_bhavdata_full_20062024")
    n_0627 = t.count("sec_bhavdata_full_27062024")
    up.run(UpdateOptions(now=_now("2024-06-28", "21:00")))
    assert t.count("sec_bhavdata_full_20062024") == n_0620          # never requested again
    assert t.count("sec_bhavdata_full_27062024") > n_0627          # still retried
    assert HOLIDAY not in "".join(t.requests)                       # known holiday never requested
    assert date(2024, 6, 20) in store.holiday_dates()


def test_raw_downloads_cached_across_runs(tmp_path):
    w = World()
    up, store, t, src = _updater(tmp_path, w)
    up.run(UpdateOptions(now=_now("2024-06-28")))
    n = t.count("sec_bhavdata_full_")
    store2 = Store(up.cfg)
    with store2.connect() as conn:
        conn.execute("DELETE FROM bhavcopy_days")                    # forget what was stored ...
    up.run(UpdateOptions(now=_now("2024-06-28", "21:00")))
    assert t.count("sec_bhavdata_full_") == n                       # ... raw cache still avoids re-downloads


def test_reference_backfill_runs_once_then_only_recent(tmp_path):
    w = World()
    up, store, t, src = _updater(tmp_path, w)
    s1 = up.run(UpdateOptions(now=_now("2024-06-28")))
    assert s1["steps"]["corporate_actions"]["detail"]["from"] == START
    assert s1["steps"]["results_calendar"]["detail"]["from"] == START
    s2 = up.run(UpdateOptions(now=_now("2024-06-28", "21:00")))
    assert s2["steps"]["corporate_actions"]["detail"]["from"] == "2024-05-29"   # reference_lookback_days
    assert s2["steps"]["results_calendar"]["detail"]["from"] == "2024-05-29"


def test_yahoo_split_mismatch_is_repaired_from_bhavcopy(tmp_path):
    """Yahoo records 2x for a day where NSE announced bonus 1:1 + split 2:1 (4x)."""
    w = World()
    up, store, t, src = _updater(tmp_path, w)
    # the market: a real 4x event on 2024-05-02 (NSE bhavcopy + announcements know it)
    w.add_split("AAA", "2024-05-02", 4.0)
    orig_handler = w.handler

    def handler(url):
        if "corporates-corporateActions" in url:
            frm = datetime.strptime(url.split("from_date=")[1][:10], "%d-%m-%Y").date()
            if frm <= date(2024, 5, 2) <= datetime.strptime(url.split("to_date=")[1][:10], "%d-%m-%Y").date():
                return 200, json.dumps([
                    {"symbol": "AAA", "subject": "Bonus 1:1", "exDate": "02-May-2024"},
                    {"symbol": "AAA", "subject": "Face Value Split (Sub-Division) - From Rs 2/- Per Share To Re 1/- Per Share",
                     "exDate": "02-May-2024"}]).encode()
            return 200, b"[]"
        return orig_handler(url)

    up.http = fake_http(up.cfg, FakeTransport(handler=handler))
    # ...but Yahoo's split column only says 2x (prices themselves correct)
    yahoo = w.yahoo()
    f = yahoo.frames["AAA"]
    f.loc[f["date"] == pd.Timestamp("2024-05-02"), "split_ratio"] = 2.0
    up.stocks = up.indices = yahoo
    s = up.run(UpdateOptions(now=_now("2024-06-28"), bhavcopy_full=True))
    assert list(s["steps"]["split_repairs"]["detail"]["repaired"]) == ["AAA"], s["steps"]["split_repairs"]
    aaa = store.read_stock("AAA")
    assert (aaa["source"] == "bhavcopy").all()
    assert aaa.loc[aaa["date"] == "2024-05-02", "split_ratio"].iloc[0] == 4.0
    assert aaa.loc[aaa["date"] < "2024-05-02", "adj_factor"].eq(0.25).all()
    np.testing.assert_allclose(aaa["close"], aaa["raw_close"] * aaa["adj_factor"])
    assert store.query("SELECT price_source FROM symbols WHERE symbol='AAA'")["price_source"].iloc[0] == "bhavcopy_repaired"
    # next run: AAA stays on bhavcopy and is not re-fetched from Yahoo
    yahoo.calls.clear()
    up.run(UpdateOptions(now=_now("2024-06-28", "21:00")))
    assert all("AAA" not in c[0] for c in yahoo.calls)



# ---------------------------------------------------------------- NSE-primary mode
def test_nse_primary_builds_every_stock_from_bhavcopy_and_keeps_yahoo_copy(tmp_path):
    w = World()
    w.add_split("AAA", "2024-05-02", 2.0)
    orig = w.handler

    def handler(url):
        if "corporates-corporateActions" in url:
            frm = datetime.strptime(url.split("from_date=")[1][:10], "%d-%m-%Y").date()
            to = datetime.strptime(url.split("to_date=")[1][:10], "%d-%m-%Y").date()
            ann = [{"symbol": s, "subject": "Bonus 1:1", "exDate": pd.Timestamp(d).strftime("%d-%b-%Y")}
                   for s, sp in w.splits.items() for d in sp if frm <= pd.Timestamp(d).date() <= to]
            return 200, json.dumps(ann).encode()
        return orig(url)

    up, store, t, src = _updater(tmp_path, w, primary="nse")
    up.http = fake_http(up.cfg, FakeTransport(handler=handler))
    # Yahoo is a day behind for BBB: NSE primary still has the latest session
    yahoo = w.yahoo()
    yahoo.frames["BBB"] = yahoo.frames["BBB"][yahoo.frames["BBB"]["date"] < "2024-06-28"]
    up.stocks = up.indices = yahoo
    s = up.run(UpdateOptions(now=_now("2024-06-28")))
    assert s["status"] == "ok", s["failures"]
    assert s["steps"]["stocks"]["detail"]["built"] == 3                  # AAA, BBB and delisted OLDCO
    for sym in ("AAA", "BBB", "OLDCO"):
        f = store.read_stock(sym)
        assert (f["source"] == "nse").all()
        np.testing.assert_allclose(f["close"], f["raw_close"] * f["adj_factor"])
    assert store.last_stock_date("BBB") == pd.Timestamp("2024-06-28")
    aaa = store.read_stock("AAA")
    assert aaa.loc[aaa["date"] == "2024-05-02", "split_ratio"].iloc[0] == 2.0
    assert aaa["close"].pct_change().abs().max() < 0.2
    assert (store.read_stock("AAA", "yahoo")["source"] == "yfinance").all()     # cross-check copy
    assert store.read_stock("OLDCO", "yahoo") is None


def test_weekend_special_session_found_and_empty_weekends_not_rerequested(tmp_path):
    w = World()
    special = date(2024, 6, 22)                                                 # a Saturday session
    orig = w.handler

    def handler(url):
        if "sec_bhavdata_full_22062024" in url:
            rows = w.bhav_rows(date(2024, 6, 21))
            return 200, bhav_full_csv(special, rows)
        if "sec_bhavdata_full_16062024" in url:            # a Sunday URL serving Friday's file
            return 200, bhav_full_csv(date(2024, 6, 14), w.bhav_rows(date(2024, 6, 14)))
        return orig(url)

    up, store, t, src = _updater(tmp_path, w, primary="nse")
    up.http = fake_http(up.cfg, FakeTransport(handler=handler))
    tr = up.http._transport
    s = up.run(UpdateOptions(now=_now("2024-06-28")))
    assert s["steps"]["bhavcopy"]["detail"]["weekend_sessions_found"] == ["2024-06-22"]   # not 06-16
    assert date(2024, 6, 16) not in store.bhavcopy_dates()
    assert pd.Timestamp(special) in set(store.read_stock("AAA")["date"])
    n_sat = tr.count("sec_bhavdata_full_15062024")
    assert n_sat == 1                                                           # one probe, primary format only
    up.run(UpdateOptions(now=_now("2024-06-28", "21:00")))
    assert tr.count("sec_bhavdata_full_15062024") == 1                          # recorded; never asked again
