import importlib

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture
def client(small_run, monkeypatch):
    res, _run_dir, out = small_run
    monkeypatch.setenv("RUNS_DIR", str(out))
    api = importlib.reload(importlib.import_module("app.api"))
    return TestClient(api.app), res["run_id"]


def test_health_latest_and_by_id(client):
    c, run_id = client
    assert c.get("/health").json() == {"status": "ok"}
    assert c.get("/runs").json() == [run_id]
    assert c.get("/runs/latest").json()["run_id"] == run_id
    assert c.get(f"/runs/{run_id}/report").status_code == 200


def test_forecast_and_capacity_endpoints_filter_by_node(client):
    c, run_id = client
    rows = c.get(f"/runs/{run_id}/forecasts", params={"node": "CA_1"}).json()
    assert rows and {r["node"] for r in rows} == {"CA_1"}
    assert {"forecast_origin", "target_date", "horizon", "model_version", "q90"} <= set(rows[0])
    cap = c.get(f"/runs/{run_id}/capacity", params={"node": "CA_1"}).json()
    assert cap and "headcount" in cap[0]


def test_rejects_path_traversal_and_unknown_ids(client):
    c, _ = client
    assert c.get("/runs/..%2F..%2Fetc").status_code in (400, 404)
    assert c.get("/runs/abcdef123456").status_code == 404
    assert c.post("/runs/latest").status_code == 405  # read-only
