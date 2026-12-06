"""Read-only API over finished forecast runs. It serves artifacts; it never trains, forecasts or schedules."""
from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

RUNS_DIR = Path(os.environ.get("RUNS_DIR", "artifacts/runs"))
RUN_ID = re.compile(r"^[0-9a-f]{12}$")
NODE = re.compile(r"^[A-Za-z0-9_]{1,40}$")

app = FastAPI(title="Demand forecast results", version="0.1.0")


def _run_dir(run_id: str) -> Path:
    if run_id == "latest":
        latest = RUNS_DIR / "LATEST"
        if not latest.exists():
            raise HTTPException(404, "no runs yet")
        run_id = latest.read_text().strip()
    if not RUN_ID.match(run_id):  # blocks path traversal
        raise HTTPException(400, "invalid run id")
    d = RUNS_DIR / run_id
    if not d.is_dir():
        raise HTTPException(404, "run not found")
    return d


def _rows(path: Path, node: str | None, horizon: int | None) -> list[dict]:
    if node is not None and not NODE.match(node):
        raise HTTPException(400, "invalid node")
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if node is not None:
        rows = [r for r in rows if r["node"] == node]
    if horizon is not None:
        rows = [r for r in rows if int(r["horizon"]) == horizon]
    return rows


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/runs")
def list_runs() -> list[str]:
    if not RUNS_DIR.exists():
        return []
    return sorted(p.name for p in RUNS_DIR.iterdir() if p.is_dir() and RUN_ID.match(p.name))


@app.get("/runs/{run_id}")
def get_run(run_id: str) -> dict:
    return json.loads((_run_dir(run_id) / "results.json").read_text(encoding="utf-8"))


@app.get("/runs/{run_id}/forecasts")
def get_forecasts(run_id: str, node: str | None = None,
                  horizon: int | None = Query(None, ge=1, le=56)) -> list:
    """Persisted batch forecast: forecast_origin, target_date, horizon, model_version and quantiles."""
    return _rows(_run_dir(run_id) / "forecasts.csv", node, horizon)


@app.get("/runs/{run_id}/capacity")
def get_capacity(run_id: str, node: str | None = None,
                 horizon: int | None = Query(None, ge=1, le=56)) -> list:
    """Staffing recommendation per store-day (cost-optimal quantile -> hours -> headcount)."""
    return _rows(_run_dir(run_id) / "capacity_recommendations.csv", node, horizon)


@app.get("/runs/{run_id}/report", response_class=HTMLResponse)
def get_report(run_id: str) -> str:
    return (_run_dir(run_id) / "report.html").read_text(encoding="utf-8")
