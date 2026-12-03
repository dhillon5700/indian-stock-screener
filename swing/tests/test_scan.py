"""Scanner integration: point-in-time universe, trend filter, raw-price floor, event notes,
and the /swing/scan endpoint + CLI."""
from __future__ import annotations

import json
from datetime import date, time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from swing import DISCLAIMER, main as cli, services
from swing.api import create_api
from swing.data.calendar import TradingCalendar
from swing.data.store import Store
from swing.scanner.scan import scan_date
from swing.tests.fakes import business_days, index_frame, make_cfg

DAYS = business_days("2023-01-02", "2024-12-31")


def breakout_frame(scale: float = 1.0, adj_factor: float = 1.0) -> pd.DataFrame:
    """~300 sessions of uptrend, a 25-session flat base, then a 3% breakout on 2x volume.
    Prices = ``scale`` x the path; ``adj_factor`` < 1 means a later split (raw = adjusted / factor)."""
    n = 330
    up = 200 * np.exp(np.cumsum(np.full(n - 26, 0.003)))
    base = up[-1] * (1 + 0.004 * np.sin(np.arange(25) / 2))
    level = base.max() * 1.004
    closes = np.r_[up, base, level * 1.02] * scale
    opens = np.r_[closes[0], closes[:-1]]
    highs = np.maximum(opens, closes) * 1.004
    lows = np.minimum(opens, closes) * 0.996
    lows[-1], highs[-1] = level * scale * 0.999, closes[-1] * 1.002
    vols = np.full(n, 6e6 / scale)
    vols[-1] *= 2.2
    d = DAYS[:n]
    return pd.DataFrame({"date": d, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols,
                         "raw_open": opens / adj_factor, "raw_high": highs / adj_factor, "raw_low": lows / adj_factor,
                         "raw_close": closes / adj_factor, "raw_volume": vols * adj_factor,
                         "adj_factor": adj_factor, "split_ratio": 1.0, "source": "nse"})


@pytest.fixture
def world(tmp_path):
    cfg = make_cfg(tmp_path, overrides={"history.start_date": "2023-01-02"})
    store = Store(cfg)
    f = breakout_frame()
    d = pd.Timestamp(f["date"].iloc[-1]).date()
    store.write_stock("MEMBER", f)
    store.write_stock("OUTSIDER", f)                       # same chart, not an index member on d
    store.write_stock("SPLITCO", breakout_frame(scale=0.08, adj_factor=0.1))  # adjusted ~40, raw (as traded) ~400
    store.write_stock("PENNY", breakout_frame(scale=0.08))                     # raw ~40: below the Rs 50 floor
    idx = index_frame(DAYS[:330])
    store.merge_index("nifty50", idx)
    membership = pd.DataFrame([
        {"index_name": "nifty500", "symbol": s, "start_date": "2023-01-02", "end_date": None, "start_before_window": 1}
        for s in ("MEMBER", "SPLITCO", "PENNY")] + [
        {"index_name": "nifty500", "symbol": "OUTSIDER", "start_date": "2023-01-02", "end_date": "2024-01-01",
         "start_before_window": 1},
        {"index_name": "nifty50", "symbol": "MEMBER", "start_date": "2023-01-02", "end_date": None, "start_before_window": 1}])
    store.replace_table("universe_membership", membership.to_dict("records"))
    store.upsert("symbols", [{"symbol": s, "company_name": f"{s} Ltd", "industry": "Capital Goods",
                              "isin": None, "yahoo_available": None, "price_source": "nse", "first_date": None,
                              "last_date": None, "updated_at": None} for s in ("MEMBER", "SPLITCO", "PENNY", "OUTSIDER")])
    cal_d = [x.date() for x in DAYS[:330]]
    three_later = cal_d[-1 + 0] if False else None
    store.upsert("results_calendar", [
        {"symbol": "MEMBER", "meeting_date": business_days(str(d), "2025-06-30")[3].date(), "purpose": "Financial Results",
         "announced_at": f"{d}T10:00:00", "announced_at_estimated": 0, "source": "test"},
        {"symbol": "SPLITCO", "meeting_date": business_days(str(d), "2025-06-30")[2].date(), "purpose": "Financial Results",
         "announced_at": f"{business_days(str(d), '2025-06-30')[1].date()}T10:00:00",   # announced AFTER d
         "announced_at_estimated": 0, "source": "test"}])
    store.upsert("fno_ban", [{"date": d, "symbol": "MEMBER"}])
    return cfg, store, d, membership


def _scan(world):
    cfg, store, d, membership = world
    cal = TradingCalendar([x.date() for x in DAYS], [], time(16, 30))
    meta = store.query("SELECT symbol, company_name, industry FROM symbols")
    return scan_date(store, cfg, d, membership, meta, store.read_index("nifty50"), cal)


def test_scan_point_in_time_universe_and_raw_price_floor(world):
    res = _scan(world)
    s = res["signals"]
    assert res["summary"]["members"] == 3                                  # OUTSIDER left the index
    assert set(s["symbol"]) == {"MEMBER", "SPLITCO"}                       # PENNY fails the raw Rs 50 floor
    m = s[s["symbol"] == "MEMBER"].iloc[0]
    assert m["setup"] == "breakout" and m["cap_bucket"] == "nifty50"
    assert m["stop"] < m["entry_ref"] < m["target"]
    assert m["target"] - m["entry_ref"] == pytest.approx(2 * (m["entry_ref"] - m["stop"]))


def test_scan_event_notes_are_point_in_time(world):
    s = _scan(world)["signals"].set_index("symbol")
    assert s.loc["MEMBER", "sessions_to_results"] == 3
    assert "blackout" in s.loc["MEMBER", "notes"] and "F&O ban" in s.loc["MEMBER", "notes"]
    assert np.isnan(s.loc["SPLITCO", "sessions_to_results"])              # announced after the scan date


def test_scan_ignores_data_after_scan_date(world):
    cfg, store, d, membership = world
    before = _scan(world)["signals"]
    f = store.read_stock("MEMBER")
    extra = f.tail(5).copy()
    extra["date"] = list(DAYS[330:335])
    extra[["open", "high", "low", "close"]] *= 0.5                         # a crash after d
    store.write_stock("MEMBER", pd.concat([f, extra]))
    after = _scan(world)["signals"]
    pd.testing.assert_frame_equal(before.drop(columns="features"), after.drop(columns="features"))


def test_scan_endpoint_and_cli(world, monkeypatch, capsys):
    cfg, store, d, membership = world
    from swing.tests.fakes import FakeTransport, fake_http

    def factory():
        return services.Context(cfg, Store(cfg), fake_http(cfg, FakeTransport()), None, None,
                                clock=lambda: pd.Timestamp(f"{d} 18:00", tz="Asia/Kolkata").to_pydatetime())
    with TestClient(create_api(factory)) as c:
        r = c.get("/scan", params={"date": str(d)}).json()
        assert r["disclaimer"] == DISCLAIMER and r["scan_date"] == str(d)
        assert {x["symbol"] for x in r["signals"]} == {"MEMBER", "SPLITCO"}
        h = c.get("/scan", params={"date": str(d), "format": "html"})
        assert h.status_code == 200 and "MEMBER" in h.text and DISCLAIMER in h.text
    monkeypatch.setattr(services, "build_context", factory)
    assert cli.main(["--json", "scan", "--date", str(d)]) == 0
    assert json.loads(capsys.readouterr().out)["summary"]["signals"] == 2


def test_signal_frame_has_unique_columns(world):
    s = _scan(world)["signals"]
    assert not s.columns.duplicated().any()


def test_backtest_runs_and_is_served(world, monkeypatch):
    """End-to-end wiring on the scan test world: grid runs, report saved, endpoints serve it."""
    cfg, store, d, membership = world
    cfg2 = cfg.with_overrides({"backtest.start_date": "2023-06-01"})
    from swing.tests.fakes import FakeTransport, fake_http

    def factory():
        return services.Context(cfg2, Store(cfg2), fake_http(cfg2, FakeTransport()), None, None,
                                clock=lambda: pd.Timestamp(f"{d} 18:00", tz="Asia/Kolkata").to_pydatetime())
    ctx = factory()
    out = services.backtest(ctx, ["fixed_2r"], ["atr"], [False])
    assert out["disclaimer"] == DISCLAIMER and len(out["variants"]) == 1
    assert out["headline"] == "fixed_2r|atr|regime_off"
    assert set(out["benchmarks"]) >= {"nifty50_buy_hold", "fund_13pct_post_tax"}
    with TestClient(create_api(factory)) as c:
        runs = c.get("/backtest").json()["runs"]
        assert runs[0]["run_id"] == out["run_id"]
        got = c.get(f"/backtest/{out['run_id']}").json()
        assert got["run_id"] == out["run_id"]
        html = c.get(f"/backtest/{out['run_id']}", params={"format": "html"})
        assert html.status_code == 200 and DISCLAIMER in html.text and "data:image/png;base64" in html.text
        assert c.get("/backtest/nope").status_code == 404


def test_momentum_runs_and_is_served(world):
    cfg, store, d, membership = world
    cfg2 = cfg.with_overrides({"momentum.start_date": "2023-06-01", "momentum.min_history_sessions": 60,
                               "momentum.lookback_months": [1, 2], "momentum.lookback_weights": {"m1": 0.5, "m2": 0.5},
                               "momentum.volatility_sessions": 40})
    from swing.tests.fakes import FakeTransport, fake_http

    def factory():
        return services.Context(cfg2, Store(cfg2), fake_http(cfg2, FakeTransport()), None, None,
                                clock=lambda: pd.Timestamp(f"{d} 18:00", tz="Asia/Kolkata").to_pydatetime())
    with TestClient(create_api(factory)) as c:
        assert c.get("/momentum").status_code == 409                        # no run yet
        out = services.momentum(factory(), True)
        assert out["disclaimer"] == DISCLAIMER and "cagr" in out["post_tax"]
        got = c.get("/momentum").json()
        assert got["run_id"] == out["run_id"]
        html = c.get("/momentum", params={"format": "html"})
        assert html.status_code == 200 and DISCLAIMER in html.text


def test_preregistered_experiment_runs_and_applies_decision_rule(world):
    cfg, store, d, membership = world
    cfg2 = cfg.with_overrides({
        "experiments.swing_cost_aware_v1.selection": {"start": "2023-06-01", "end": "2024-03-29"},
        "experiments.swing_cost_aware_v1.validation": {"start": "2024-04-01", "end": str(d)},
        "momentum.min_history_sessions": 60, "momentum.lookback_months": [1, 2],
        "momentum.lookback_weights": {"m1": 0.5, "m2": 0.5}, "momentum.volatility_sessions": 40})
    ctx = services.Context(cfg2, Store(cfg2), None, None, None)
    out = services.experiment(ctx, "swing_cost_aware_v1")
    assert out["disclaimer"] == DISCLAIMER and "baseline" in out["selection_results"]
    assert set(out["selection_results"]) == {"baseline", "long_hold", "wide_3r", "liquid_25cr", "momentum_top50",
                                             "combo_trail", "combo_wide"}
    assert out["holdout"].startswith("not run")
    v = out["verdict"]
    assert v["chosen"] is None or v["chosen"] in out["eligible"]
