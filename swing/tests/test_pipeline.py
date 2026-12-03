"""Phase 6/6b: positions file, daily pipeline (holiday skip, retries, outputs, momentum orders,
alerts), notifications, single-stock analysis and the endpoints."""
from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from swing import DISCLAIMER, services
from swing.api import create_api
from swing.data.store import Store
from swing.pipeline.positions import PositionsError, load_positions, save_positions
from swing.tests.test_scan import DAYS, breakout_frame, world  # noqa: F401  (fixture)


def _ctx(cfg, d, hhmm="18:45"):
    return services.Context(cfg, Store(cfg), None, None, None,
                            clock=lambda: pd.Timestamp(f"{d} {hhmm}", tz="Asia/Kolkata").to_pydatetime())


GOOD = [{"symbol": "member.ns", "strategy": "Swing", "qty": 10, "entry_date": "2024-03-01", "entry_price": 400.0,
         "stop": 380.0, "target": 440.0, "notes": ""},
        {"symbol": "SPLITCO", "strategy": "momentum", "qty": 50, "entry_date": "2024-02-01", "entry_price": 30.0,
         "stop": None, "target": None, "notes": "core"}]


# ---------------------------------------------------------------- positions
def test_positions_roundtrip_and_validation(world):
    cfg = world[0]
    save_positions(cfg, GOOD)
    df = load_positions(cfg)
    assert list(df["symbol"]) == ["MEMBER", "SPLITCO"] and list(df["strategy"]) == ["swing", "momentum"]
    for bad in ({**GOOD[0], "qty": -3}, {**GOOD[0], "strategy": "options"}, {**GOOD[0], "stop": 500.0},
                {**GOOD[0], "entry_date": "01/03/2024"}):
        with pytest.raises(PositionsError):
            save_positions(cfg, [bad])
    with pytest.raises(PositionsError):
        save_positions(cfg, [GOOD[0], GOOD[0]])                            # duplicate symbol


# ---------------------------------------------------------------- daily pipeline
def test_daily_skips_holidays(world):
    cfg, store, d, _ = world
    sat = pd.Timestamp(d) + pd.Timedelta(days=(5 - pd.Timestamp(d).weekday()) % 7 or 7)
    out = services.daily(_ctx(cfg, sat.date()), skip_update=True)
    assert out["skipped"].endswith("not an NSE trading day")


def test_daily_report_outputs_alerts_and_logging(world):
    cfg, store, d, _ = world
    save_positions(cfg, [{**GOOD[0], "stop": 1e9 if False else GOOD[0]["stop"]}, GOOD[1]])
    out = services.daily(_ctx(cfg, d), skip_update=True)
    assert out["disclaimer"] == DISCLAIMER and out["date"] == str(d)
    assert {w["symbol"] for w in out["watchlist"]} == {"MEMBER", "SPLITCO"}
    assert all(w["qty"] > 0 and w["stop"] < w["close"] < w["target"] for w in out["watchlist"])
    assert any("no accepted ML model" in w for w in out["warnings"])
    assert any("MEMBER (swing)" in w and "F&O ban" in w for w in out["warnings"])   # ban set in the fixture
    import os
    for f in ("report.html", "watchlist.csv", "momentum_orders.csv", "positions_status.csv", "report.json"):
        assert os.path.exists(os.path.join(out["outputs"]["dir"], f)), f
    html = open(out["outputs"]["html"]).read()
    assert DISCLAIMER in html and "tradingview.com" in html
    preds = store.query("SELECT symbol, source, model_version FROM predictions")
    assert set(preds["symbol"]) == {"MEMBER", "SPLITCO"} and preds["model_version"].isna().all()
    assert services.shortlist(_ctx(cfg, d))["date"] == str(d)


def test_daily_retries_then_warns_and_notifies(world, monkeypatch):
    cfg, store, d, _ = world
    calls, slept, sent = [], [], []
    bad = {"run_id": "x", "status": "partial", "duration_seconds": 1, "latest_session": str(d), "failures": [],
           "steps": {"bhavcopy": {"status": "ok", "detail": {"not_yet_published": [str(d)]}}}}
    monkeypatch.setattr(services, "update_data", lambda ctx, *a, **k: calls.append(1) or bad)
    from swing.pipeline.daily import run_daily

    run_daily(_ctx(cfg, d), sleep=lambda s: slept.append(s),
              notify_fn=lambda cfg, event, subject, text: sent.append(event))
    tries = int(cfg["pipeline"]["source_retries"])
    assert len(calls) == tries + 1 and len(slept) == tries
    assert sent[0] == "failure" and sent[-1] == "shortlist"


def test_momentum_orders_on_last_session_of_month(world, monkeypatch):
    cfg, store, d, _ = world
    from swing.data.calendar import TradingCalendar
    from swing.pipeline.momentum_live import live_momentum
    from swing.pipeline.regime import regime_summary

    cal = TradingCalendar.from_store(store, cfg)
    cfg2 = cfg.with_overrides({"momentum.min_history_sessions": 60, "momentum.lookback_months": [1, 2],
                               "momentum.lookback_weights": {"m1": 0.5, "m2": 0.5}, "momentum.volatility_sessions": 40,
                               "momentum.hold_top_n": 2, "momentum.exit_rank_below": 3})
    reg = regime_summary(store, cfg2, d) | {"above_sma200": True}
    month_end = max(x for x in cal.sessions_between(date(2024, 1, 1), d) if cal.next_session(x).month != x.month)
    pos = pd.DataFrame([{"symbol": "PENNY", "strategy": "momentum", "qty": 5, "entry_date": date(2024, 1, 1),
                         "entry_price": 30.0, "stop": np.nan, "target": np.nan, "notes": ""}])
    m = live_momentum(store, cfg2, month_end, pos, cal, reg)
    assert m["rebalance_at_next_open"] and m["orders"] is not None
    assert all(b["qty"] > 0 for b in m["orders"]["buy"]) and len(m["orders"]["buy"]) <= 2
    mid = cal.previous_session(month_end)
    m2 = live_momentum(store, cfg2, mid, pos, cal, reg)
    assert not m2["rebalance_at_next_open"] and m2["orders"] is None and m2["preview"] is not None
    off = live_momentum(store, cfg2, month_end, pos, cal, reg | {"above_sma200": False})
    assert off["target_names"] == 1                                       # half of 2 while risk-off


# ---------------------------------------------------------------- notifications
def test_notifications_use_env_and_never_break(world, monkeypatch):
    cfg = world[0].with_overrides({"notifications.telegram.enabled": True})
    from swing.pipeline.notify import notify

    posted = []
    monkeypatch.setenv("SWING_TELEGRAM_TOKEN", "t")
    monkeypatch.setenv("SWING_TELEGRAM_CHAT_ID", "c")
    ok = notify(cfg, "shortlist", "subj", "body", post=lambda url, data, timeout: posted.append((url, data)) or
                type("R", (), {"status_code": 200})())
    assert ok == ["telegram"] and DISCLAIMER in posted[0][1]["text"]
    monkeypatch.delenv("SWING_TELEGRAM_TOKEN")
    assert notify(cfg, "shortlist", "subj", "body") == []                 # missing env: logged, not raised


# ---------------------------------------------------------------- analyze (6b)
def test_analyze_known_breakout(world):
    cfg, store, d, _ = world
    a = services.analyze(_ctx(cfg, d), "member.ns")
    assert a["symbol"] == "MEMBER" and a["as_of"] == str(d)
    assert [s["setup"] for s in a["active_setups"]] == ["breakout"]
    s = a["active_setups"][0]
    assert s["stop"] < s["entry_ref"] < s["target"] and s["qty"] > 0 and s["probability"] is None
    assert "no accepted model" in s["probability_note"]
    assert a["trend_filter"]["pass"] and a["events"]["fno_ban_today"]
    assert store.query("SELECT COUNT(*) AS n FROM predictions WHERE source='analyze'")["n"].iloc[0] == 1


def test_analyze_no_active_setup_shows_what_would_trigger(world):
    cfg, store, d, _ = world
    earlier = pd.Timestamp(DAYS[320]).date()
    a = services.analyze(_ctx(cfg, d), "MEMBER", earlier)
    assert a["active_setups"] == [] and a["nearest_setups"] and "not a live signal" in a["if_it_triggers"]


def test_analyze_unknown_symbol_suggests(world):
    cfg, store, d, _ = world
    with pytest.raises(services.SymbolNotFoundError) as e:
        services.analyze(_ctx(cfg, d), "MEMBR")
    assert "MEMBER" in e.value.suggestions


def test_analyze_uses_no_data_after_the_date(world):
    cfg, store, d, _ = world
    earlier = pd.Timestamp(DAYS[320]).date()
    before = services.analyze(_ctx(cfg, d), "MEMBER", earlier)
    f = store.read_stock("MEMBER")
    f.loc[pd.to_datetime(f["date"]) > pd.Timestamp(earlier), ["open", "high", "low", "close"]] *= 0.3
    store.write_stock("MEMBER", f)
    after = services.analyze(_ctx(cfg, d), "MEMBER", earlier)
    assert before["price"] == after["price"] and before["trend_filter"] == after["trend_filter"]
    assert before["nearest_setups"] == after["nearest_setups"]


def test_endpoints(world):
    cfg, store, d, _ = world
    with TestClient(create_api(lambda: _ctx(cfg, d))) as c:
        assert c.get("/shortlist").status_code == 409
        r = c.put("/positions", json=GOOD)
        assert r.status_code == 200 and r.json()["saved"] == 2
        assert [p["symbol"] for p in c.get("/positions").json()["positions"]] == ["MEMBER", "SPLITCO"]
        assert c.put("/positions", json=[{**GOOD[0], "qty": 0}]).status_code == 422
        a = c.get("/analyze/MEMBER")
        assert a.status_code == 200 and a.json()["symbol"] == "MEMBER"
        assert DISCLAIMER in c.get("/analyze/MEMBER", params={"format": "html"}).text
        assert "setup" in c.get("/analyze/MEMBER", params={"format": "csv"}).text
        nf = c.get("/analyze/MEMBR")
        assert nf.status_code == 404 and "MEMBER" in nf.json()["suggestions"]
