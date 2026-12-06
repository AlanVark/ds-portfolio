"""Read-only results API. It serves finished runs and pending offer proposals; it never approves or sends
offers (approval happens outside this service, by a named person)."""
from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

RUNS_DIR = Path(os.environ.get("RUNS_DIR", "artifacts/runs"))
RUN_ID = re.compile(r"^[0-9a-f]{12}$")

app = FastAPI(title="Churn decision engine results", version="0.1.0")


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
    return json.loads((_run_dir(run_id) / "results.json").read_text())


@app.get("/runs/{run_id}/report", response_class=HTMLResponse)
def get_report(run_id: str) -> str:
    return (_run_dir(run_id) / "report.html").read_text()


@app.get("/runs/{run_id}/recommendations")
def get_recommendations(run_id: str, limit: int = 100) -> list[dict]:
    path = _run_dir(run_id) / "recommendations.csv"
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return rows[: max(0, min(limit, 1000))]
