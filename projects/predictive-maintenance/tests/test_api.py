import importlib

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from reliability.cli import synthetic_data  # noqa: E402
from reliability.pipeline import run, write_artifacts  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch, make_cfg):
    cfg = make_cfg()
    res = run(synthetic_data(1), cfg, tmp_path)
    write_artifacts(res, tmp_path)
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    api = importlib.reload(importlib.import_module("app.api"))
    return TestClient(api.app), res["run_id"]


def test_latest_and_by_id(client):
    c, run_id = client
    assert c.get("/health").json() == {"status": "ok"}
    assert c.get("/runs").json() == [run_id]
    assert c.get("/runs/latest").json()["run_id"] == run_id
    assert c.get(f"/runs/{run_id}/report").status_code == 200
    assert "precision_at_k" in c.get(f"/runs/{run_id}/summary").json()


def test_rejects_path_traversal_and_unknown_ids(client):
    c, _ = client
    assert c.get("/runs/..%2F..%2Fetc").status_code in (400, 404)
    assert c.get("/runs/abcdef123456").status_code == 404
