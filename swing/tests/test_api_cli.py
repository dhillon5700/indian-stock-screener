"""/swing endpoints (FastAPI test client) and the CLI, against the fake market."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from swing import DISCLAIMER, main as cli, services
from swing.api import create_api
from swing.data.store import Store
from swing.tests.fakes import FakeTransport, fake_http, make_cfg
from swing.tests.test_updater import START, World, _now


@pytest.fixture
def ctx_factory(tmp_path):
    world = World()
    cfg = make_cfg(tmp_path, overrides={"history.start_date": START, "update.bhavcopy_recent_sessions": 10},
                   change_log_rows=["2024-03-01,nifty500,remove,OLDCO,removed + delisted"])
    src = world.yahoo()

    def factory() -> services.Context:
        return services.Context(cfg, Store(cfg), fake_http(cfg, FakeTransport(handler=world.handler)), src, src,
                                clock=lambda: _now("2024-06-28"))
    return factory


@pytest.fixture
def client(ctx_factory):
    api = create_api(ctx_factory)
    with TestClient(api) as c:
        c.app_state = api.state
        yield c


def _update(client, params=None):
    r = client.post("/update-data", params=params or {})
    assert r.status_code == 202 and r.json()["disclaimer"] == DISCLAIMER
    job_id = r.json()["job_id"]
    client.app_state.jobs.wait(job_id, timeout=60)
    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "done", job
    return job


def test_endpoints_before_any_update(client):
    assert client.get("/quality").status_code == 409
    assert client.get("/universe").json()["disclaimer"] == DISCLAIMER
    home = client.get("/")
    assert home.status_code == 200 and DISCLAIMER in home.text
    assert client.get("/", params={"format": "json"}).json()["last_update"] is None
    assert client.get("/jobs/nope").status_code == 404


def test_update_quality_universe_flow(client):
    job = _update(client, {"bhavcopy_full": "true"})
    assert job["result"]["status"] == "ok" and job["result"]["disclaimer"] == DISCLAIMER

    q = client.get("/quality").json()
    assert q["disclaimer"] == DISCLAIMER and q["summary"]["stocks_checked"] == 3
    assert q["survivorship"]["warning"]                               # change log not audited yet
    qh = client.get("/quality", params={"format": "html"})
    assert qh.status_code == 200 and DISCLAIMER in qh.text

    before = client.get("/universe", params={"date": "2024-02-15"}).json()
    after = client.get("/universe", params={"date": "2024-03-05"}).json()
    assert {m["symbol"] for m in before["members"]} == {"AAA", "BBB", "OLDCO"}
    assert {m["symbol"] for m in after["members"]} == {"AAA", "BBB"}
    assert {m["symbol"]: m["cap_bucket"] for m in after["members"]} == {"AAA": "nifty50", "BBB": "next50"}
    uh = client.get("/universe", params={"date": "2024-03-05", "format": "html"})
    assert uh.status_code == 200 and "OLDCO" not in uh.text and DISCLAIMER in uh.text


def test_cli_calls_the_same_services(ctx_factory, monkeypatch, capsys):
    monkeypatch.setattr(services, "build_context", lambda: ctx_factory())
    assert cli.main(["quality"]) == 3                                  # not ready yet
    assert cli.main(["--json", "update-data"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok" and out["disclaimer"] == DISCLAIMER
    assert cli.main(["--json", "universe", "--date", "2024-06-28"]) == 0
    uni = json.loads(capsys.readouterr().out)
    assert uni["count"] == 2
    assert cli.main(["--json", "paper"]) == 0                           # Phase 7: implemented
    assert json.loads(capsys.readouterr().out)["disclaimer"] == DISCLAIMER
