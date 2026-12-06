import importlib

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from fleet_opt.data import sample_network  # noqa: E402
from fleet_opt.pipeline import run, write_artifacts  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch, make_cfg, fixtures_dir):
    cfg = make_cfg()
    v, z = sample_network()
    res = run(cfg, v, z, fixtures_dir / "solomon", skip_analysis=True)
    write_artifacts(res, tmp_path)
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    monkeypatch.setenv("FLEET_OPT_CONFIG", str(fixtures_dir.parents[1] / "configs" / "default.yaml"))
    api = importlib.reload(importlib.import_module("app.api"))
    return TestClient(api.app), res["run_id"]


def test_latest_and_by_id(client):
    c, run_id = client
    assert c.get("/health").json() == {"status": "ok"}
    assert c.get("/runs").json() == [run_id]
    assert c.get("/runs/latest").json()["run_id"] == run_id
    assert c.get(f"/runs/{run_id}/report").status_code == 200


def test_rejects_path_traversal_and_unknown_ids(client):
    c, _ = client
    assert c.get("/runs/..%2F..%2Fetc").status_code in (400, 404)
    assert c.get("/runs/abcdef123456").status_code == 404


def test_plan_endpoint_refuses_infeasible_input(client):
    c, _ = client
    v, z = sample_network()
    body = {"vehicles": v.to_dict("records"), "zones": z.assign(x_km=z["x_km"] * 50).to_dict("records"),
            "time_limit_s": 2}
    r = c.post("/plan", json=body)
    assert r.status_code == 422 and r.json()["detail"]["status"] == "REFUSED"
