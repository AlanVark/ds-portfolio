"""Read-only assistant service.

* GET  /health, /runs, /runs/{run_id}, /runs/{run_id}/report  - finished evaluation runs
* POST /ask {"question": str}                                   - one bounded, read-only assistant turn

The role comes from the X-Role header here for demonstration; in production it must come from the
identity provider, never from the client. The service has no write path to any data store: the query
tool opens DuckDB read_only and accepts only allowlisted templates. Logs carry hashes and versions,
not question or answer text.
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from grounded_assistant.assistant import audit_record
from grounded_assistant.config import load_config
from grounded_assistant.pipeline import build_assets, build_pipeline

RUNS_DIR = Path(os.environ.get("RUNS_DIR", "artifacts/runs"))
CONFIG = os.environ.get("ASSISTANT_CONFIG", "configs/default.yaml")
DATA_DIR = os.environ.get("ASSISTANT_DATA_DIR") or None
RUN_ID = re.compile(r"^[0-9a-f]{12}$")
log = logging.getLogger("grounded_assistant.api")

app = FastAPI(title="Grounded analytics assistant (read-only)", version="0.1.0")
_STATE: dict = {}


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def _assistant():
    if "assistant" not in _STATE:
        cfg = load_config(CONFIG)
        assets = build_assets(cfg, DATA_DIR)
        _STATE["assistant"] = build_pipeline(cfg.evaluation.headline_pipeline, assets, cfg)
        _STATE["versions"] = {"corpus_version": assets.corpus.version, "data_version": assets.data_version}
    return _STATE["assistant"]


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


@app.post("/ask")
def ask(req: AskRequest, x_role: str = Header("analyst")) -> dict:
    a = _assistant()
    turn = a.ask(req.question, x_role)
    log.info(json.dumps(audit_record(turn, a.name, _STATE["versions"])))
    return turn.response.model_dump()
