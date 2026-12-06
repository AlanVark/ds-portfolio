"""Results API. Serves finished runs read-only and computes plan recommendations; it never dispatches.

POST /plan refuses infeasible input with reasons (HTTP 422) or returns the validated recommendation, whose
`status` says whether it is OPTIMAL, FEASIBLE_TIMEOUT (not proven optimal) or FALLBACK_HEURISTIC.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from fleet_opt.config import load_config
from fleet_opt.data import DataContractError, InfeasibleInputError
from fleet_opt.pipeline import jsonable
from fleet_opt.service import recommend

RUNS_DIR = Path(os.environ.get("RUNS_DIR", "artifacts/runs"))
CONFIG = os.environ.get("FLEET_OPT_CONFIG", "configs/default.yaml")
RUN_ID = re.compile(r"^[0-9a-f]{12}$")

app = FastAPI(title="Fleet optimisation", version="0.1.0")


class PlanRequest(BaseModel):
    vehicles: list[dict] = Field(min_length=1)
    zones: list[dict] = Field(min_length=1)
    time_limit_s: float = Field(10.0, gt=0, le=120)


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


@app.post("/plan")
def plan(req: PlanRequest) -> dict:
    cfg = load_config(CONFIG)
    try:
        rec = recommend(pd.DataFrame(req.vehicles), pd.DataFrame(req.zones), cfg,
                        time_limit_s=req.time_limit_s)
    except DataContractError as exc:
        raise HTTPException(422, {"status": "REJECTED", "reasons": [str(exc)]}) from exc
    except InfeasibleInputError as exc:
        raise HTTPException(422, {"status": "REFUSED", "reasons": exc.reasons}) from exc
    rec.pop("solver_log", None)
    return json.loads(json.dumps(rec, default=jsonable))
