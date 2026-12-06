import importlib
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from exptoolkit.config import load_config  # noqa: E402
from exptoolkit.pipeline import run_analysis, write_artifacts  # noqa: E402
from exptoolkit.simulate import simulate_hillstrom_like  # noqa: E402

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture
def client(tmp_path, monkeypatch):
    cfg = load_config(CONFIG_PATH)
    cfg = cfg.model_copy(update={"analysis": cfg.analysis.model_copy(update={"n_boot": 299})})
    res = run_analysis(simulate_hillstrom_like(1500, seed=2), cfg)
    write_artifacts(res, tmp_path)
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    api = importlib.reload(importlib.import_module("app.api"))
    return TestClient(api.app), res["run_id"]


def test_latest_and_by_id(client):
    c, run_id = client
    assert c.get("/health").json() == {"status": "ok"}
    assert c.get("/runs").json() == [run_id]
    assert c.get("/runs/latest").json()["run_id"] == run_id
    assert c.get(f"/runs/{run_id}/effects").json()[0]["arm"]
    assert c.get(f"/runs/{run_id}/report").status_code == 200


def test_rejects_path_traversal_and_unknown_ids(client):
    c, _ = client
    assert c.get("/runs/..%2F..%2Fetc").status_code in (400, 404)
    assert c.get("/runs/abcdef123456").status_code == 404
