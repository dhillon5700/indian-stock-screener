"""Phase 7: outcome resolution, drift (PSI and live-vs-expected), paper trading, retrain
schedule, champion promote/rollback, champion scoring in daily/analyze, endpoints."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from swing import DISCLAIMER, services
from swing.api import create_api
from swing.models.registry import list_models, save_model
from swing.tests.test_pipeline import _ctx
from swing.tests.test_scan import world  # noqa: F401  (fixture)
from swing.tracking.dashboard import dashboard, psi
from swing.tracking.outcomes import resolve_outcomes
from swing.tracking.predictions import log_predictions, read_predictions
from swing.tracking.retrain import promote_version, retrain_due, rollback_to


def test_psi_detects_shift_only():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 500), 10) < 0.05
    assert psi(ref, rng.normal(1.5, 1, 500), 10) > 0.25
    assert np.isnan(psi(ref, ref[:5], 10))                                    # too few recent values


def test_outcomes_resolve_with_next_open_entry(world):
    cfg, store, d, _ = world
    f = store.read_stock("MEMBER")
    f = f[pd.to_datetime(f["date"]) <= pd.Timestamp(d)].reset_index(drop=True)
    i = len(f) - 40
    sd = pd.Timestamp(f["date"].iloc[i]).date()
    entry = float(f["open"].iloc[i + 1])
    win_target = float(f["high"].iloc[i + 1:i + 4].max()) * 0.999            # reached within 3 bars
    low1 = float(f["low"].iloc[i + 1])
    rows = [{"signal_date": sd, "symbol": "MEMBER", "setup": "win", "p_win": None, "entry_ref": entry,
             "stop": entry * 0.5, "target": max(win_target, entry * 1.0001)},
            {"signal_date": sd, "symbol": "MEMBER", "setup": "loss", "p_win": None, "entry_ref": entry,
             "stop": (low1 + entry) / 2 if low1 < entry else entry * 0.9999, "target": entry * 10},
            {"signal_date": d, "symbol": "MEMBER", "setup": "fresh", "p_win": None, "entry_ref": entry,
             "stop": entry * 0.5, "target": entry * 10}]
    log_predictions(store, "daily", rows, None, 20)
    res = resolve_outcomes(store, cfg, d)
    assert res == {"closed_now": 2, "still_open": 1, "no_data": 0}
    p = read_predictions(store).set_index("setup")
    assert p.loc["win", "outcome_label"] == 1 and p.loc["win", "outcome_r"] > 0
    assert p.loc["loss", "outcome_label"] == 0 and p.loc["loss", "outcome_r"] == pytest.approx(-1.0)
    assert p.loc["fresh", "status"] == "open"
    assert resolve_outcomes(store, cfg, d)["closed_now"] == 0                 # idempotent


def test_performance_drift_alert(world):
    cfg, store, d, _ = world
    rows = [{"signal_date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=k), "symbol": f"S{k}", "setup": "breakout",
             "p_win": 0.6, "entry_ref": 100, "stop": 95, "target": 110} for k in range(30)]
    log_predictions(store, "daily", rows, "vX", 20)
    labels = [1 if k % 5 == 0 else 0 for k in range(30)]                      # 20% vs 60% expected
    with store.connect() as conn:
        for k, lab in enumerate(labels):
            conn.execute("UPDATE predictions SET status='closed', outcome_label=?, outcome_r=?, outcome_date=? "
                         "WHERE symbol=?", (lab, 2.0 if lab else -1.0, f"2024-03-{k % 28 + 1:02d}", f"S{k}"))
    out = dashboard(store, cfg, d, include_features=False)
    assert out["live"]["expected_hit_rate"] == pytest.approx(0.6) and out["live"]["hit_rate"] == pytest.approx(0.2)
    assert any(a.startswith("performance drift") for a in out["alerts"])
    assert out["live"]["max_drawdown_r"] < 0 and out["disclaimer"] == DISCLAIMER
    with store.connect() as conn:                                              # fewer than the minimum: no alert
        conn.execute("UPDATE predictions SET status='open' WHERE symbol NOT IN ('S0','S1','S2')")
    out = dashboard(store, cfg, d, include_features=False)
    assert out["alerts"] == [] and "drift is assessed from" in out["live"]["note"]


def test_retrain_due_schedule(world):
    cfg, store, d, _ = world
    on = cfg.with_overrides({"tracking.retrain.enabled": True})
    assert retrain_due(store, cfg, date(2026, 9, 30), True) is None             # disabled
    assert retrain_due(store, on, date(2026, 9, 30), False) == "never retrained"
    store.set_meta("last_retrain", "2026-09-28T19:00:00+05:30")                 # Monday, same ISO week
    assert retrain_due(store, on, date(2026, 9, 30), False) is None
    assert retrain_due(store, on, date(2026, 9, 30), True) is None             # drift, but retrained 2 days ago
    assert retrain_due(store, on, date(2026, 10, 1), True) == "drift alert"
    assert retrain_due(store, on, date(2026, 10, 5), False) == "weekly schedule"
    monthly = on.with_overrides({"tracking.retrain.schedule": "monthly"})
    assert retrain_due(store, monthly, date(2026, 9, 30), False) is None
    assert retrain_due(store, monthly, date(2026, 10, 1), False) == "monthly schedule"


def test_promote_and_rollback(world):
    cfg, store, d, _ = world
    v1 = save_model(store, cfg, {"classifier": "m1"}, {})
    v2 = save_model(store, cfg, {"classifier": "m2"}, {})
    v3 = save_model(store, cfg, {"classifier": "m3"}, {})
    status = lambda: {m["version"]: m["status"] for m in list_models(store)}  # noqa: E731
    promote_version(store, v1)
    promote_version(store, v2)
    assert status() == {v1: "retired", v2: "champion", v3: "candidate"}
    with pytest.raises(ValueError):
        rollback_to(store, v3)                                                  # never deployed
    with pytest.raises(KeyError):
        promote_version(store, "v99")
    rollback_to(store, v1)
    assert status() == {v1: "champion", v2: "rolled_back", v3: "candidate"}
    events = store.query("SELECT action, version FROM model_events")
    assert list(events["action"]) == ["promote", "promote", "rollback"]
    with TestClient(create_api(lambda: _ctx(cfg, d))) as c:
        assert c.post(f"/models/{v3}/promote").json()["champion"] == v3
        assert c.post(f"/models/{v3}/rollback").status_code == 200
        assert c.post("/models/v99/promote").status_code == 404
        assert c.post(f"/models/{v2}/rollback").json()["champion"] == v2
        r = save_model(store, cfg, {"classifier": "m4"}, {})
        assert c.post(f"/models/{r}/rollback").status_code == 409


def _fake_champion(store, cfg, monkeypatch, p=0.62):
    v = save_model(store, cfg, {"classifier": "fake"}, {"trained_through": "2024-01-31"})
    promote_version(store, v)

    def fake_score(store_, cfg_, signals, top_drivers=5):
        n = len(signals)
        return {"p": np.full(n, p), "ev_pct": np.full(n, 0.01), "model_version": v, "trained_through": "2024-01-31",
                "drivers": [[{"feature": "rsi", "shap": 0.1, "value": 60.0}] for _ in range(n)]}
    import swing.models.scoring as scoring
    monkeypatch.setattr(scoring, "score_signals", fake_score)
    return v


def test_champion_scores_daily_and_analyze(world, monkeypatch):
    cfg, store, d, _ = world
    v = _fake_champion(store, cfg, monkeypatch)
    out = services.daily(_ctx(cfg, d), skip_update=True)
    members = [w for w in out["watchlist"]]
    assert members and all(w["p_win"] == pytest.approx(0.62) and w["model"].startswith(v) for w in members)
    preds = store.query("SELECT source, p_win, model_version FROM predictions")
    assert (preds["model_version"] == v).all() and np.allclose(preds["p_win"], 0.62)
    assert "tracking" in out
    a = services.analyze(_ctx(cfg, d), "MEMBER")
    s = a["active_setups"][0]
    assert s["probability"] == pytest.approx(0.62) and v in s["probability_note"] and s["drivers"][0]["feature"] == "rsi"
    o = services.analyze(_ctx(cfg, d), "OUTSIDER")                              # not a member: never scored
    assert all(x["probability"] is None and "members only" in x["probability_note"] for x in o["active_setups"])


def test_paper_trading_and_endpoints(world):
    cfg, store, d, _ = world
    late = cfg.with_overrides({"tracking.paper.start_date": str(d)})
    assert services.paper(_ctx(late, d))["status"].startswith("paper trading starts")
    early = cfg.with_overrides({"tracking.paper.start_date": str((pd.Timestamp(d) - pd.Timedelta(days=90)).date())})
    out = services.paper(_ctx(early, d))
    assert out["status"] == "ok" and set(out["books"]) == {"momentum", "swing_watchlist"}
    assert all(b["days"] > 40 and b["equity"][-1]["date"] == str(d) for b in out["books"].values())
    with TestClient(create_api(lambda: _ctx(early, d))) as c:
        t = c.get("/tracking").json()
        assert t["disclaimer"] == DISCLAIMER and "feature_drift" in t and set(t["paper"]) == {"momentum", "swing_watchlist"}
        for page in ("/tracking", "/paper"):
            html = c.get(page, params={"format": "html"}).text
            assert DISCLAIMER in html
        assert c.get("/paper").json()["books"]["momentum"]["days"] > 40


def test_daily_runs_due_retrain_and_survives_failure(world, monkeypatch):
    cfg, store, d, _ = world
    on = cfg.with_overrides({"tracking.retrain.enabled": True})
    import swing.tracking.retrain as rt
    calls = []
    monkeypatch.setattr(rt, "retrain", lambda store_, cfg_, reason: calls.append(reason) or {
        "reason": reason, "version": "v9", "promoted": True, "challenger": {}, "incumbent": {}})
    out = services.daily(_ctx(on, d), skip_update=True)
    assert calls == ["never retrained"] and out["tracking"]["retrain"]["version"] == "v9"
    assert any("new champion model v9" in w for w in out["warnings"])

    def boom(*a, **k):
        raise RuntimeError("no data")
    monkeypatch.setattr(rt, "retrain", boom)
    out = services.daily(_ctx(on, d), skip_update=True)                        # still never retrained -> due
    assert any(w.startswith("retraining failed: RuntimeError") for w in out["warnings"]) and out["watchlist"]
