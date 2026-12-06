"""Read-only results API. It serves finished diagnostic runs; it never triggers a run or an action."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

RUNS_DIR = Path(os.environ.get("RUNS_DIR", "artifacts/runs"))
RUN_ID = re.compile(r"^[0-9a-f]{12}$")

app = FastAPI(title="KPI diagnostics results", version="0.1.0")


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
    """Full evidence JSON (contributions, data-quality flags, metric version, snapshot id)."""
    return json.loads((_run_dir(run_id) / "results.json").read_text(encoding="utf-8"))


@app.get("/runs/{run_id}/alert")
def get_alert(run_id: str) -> dict:
    return json.loads((_run_dir(run_id) / "alert.json").read_text(encoding="utf-8"))


@app.get("/runs/{run_id}/report", response_class=HTMLResponse)
def get_report(run_id: str) -> str:
    return (_run_dir(run_id) / "report.html").read_text(encoding="utf-8")
