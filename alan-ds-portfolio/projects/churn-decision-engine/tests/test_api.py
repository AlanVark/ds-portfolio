import importlib

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from churn_engine.pipeline import write_artifacts  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch, sim_run):
    res = sim_run[0]
    write_artifacts(res, tmp_path, charts=False)
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    api = importlib.reload(importlib.import_module("app.api"))
    return TestClient(api.app), res["run_id"]


def test_latest_by_id_and_recommendations(client):
    c, run_id = client
    assert c.get("/health").json() == {"status": "ok"}
    assert c.get("/runs").json() == [run_id]
    assert c.get("/runs/latest").json()["run_id"] == run_id
    assert c.get(f"/runs/{run_id}/report").status_code == 200
    recs = c.get(f"/runs/{run_id}/recommendations?limit=5").json()
    assert len(recs) <= 5 and all(r["approval_status"] == "PENDING_HUMAN_APPROVAL" for r in recs)


def test_rejects_path_traversal_and_unknown_ids(client):
    c, _ = client
    assert c.get("/runs/..%2F..%2Fetc").status_code in (400, 404)
    assert c.get("/runs/abcdef123456").status_code == 404
