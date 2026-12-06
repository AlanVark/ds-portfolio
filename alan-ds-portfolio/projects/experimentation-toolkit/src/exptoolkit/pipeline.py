"""Batch jobs: clean -> contract -> analyse -> immutable artifacts; and the validation suite writer."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import __version__
from .analysis import analyze_experiment
from .config import Config
from .data import clean_experiment, data_fingerprint, validate_experiment
from .results import to_jsonable

log = logging.getLogger("exptoolkit")


def run_id_for(fingerprint: str, cfg: Config) -> str:
    """sha256(data fingerprint + full config + package version)[:12]."""
    h = hashlib.sha256(fingerprint.encode())
    h.update(json.dumps(cfg.model_dump(mode="json"), sort_keys=True).encode())
    h.update(__version__.encode())
    return h.hexdigest()[:12]


def run_analysis(raw: pd.DataFrame, cfg: Config, source: str = "in-memory") -> dict:
    """Full readout of one experiment from raw unit-level rows."""
    fp = data_fingerprint(raw)
    clean, cleaning_log = clean_experiment(raw, cfg.analysis)
    contract = validate_experiment(raw, clean, cfg.analysis)
    log.info("contract ok: %s", contract.as_dict())
    res = analyze_experiment(clean, cfg)
    res["warnings"] = list(contract.warnings) + res["warnings"]
    return to_jsonable({
        "run_id": run_id_for(fp, cfg),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_version": __version__,
        "data": {"source": source, "fingerprint": fp, "rows_raw": int(len(raw)),
                 "rows_clean": int(len(clean))},
        "config": cfg.model_dump(mode="json"),
        "cleaning_log": cleaning_log,
        "contract": contract.as_dict(),
        **res,
    })


def write_artifacts(result: dict, out_dir: str | Path) -> tuple[Path, bool]:
    """Write results.json, CSVs, report.html/md under out_dir/<run_id>/ and update LATEST.

    Run folders are immutable: if results.json already exists for this run_id nothing is rewritten.
    Returns (run_dir, written).
    """
    from .report import write_report  # local import keeps matplotlib off the API path

    out = Path(out_dir)
    run_dir = out / result["run_id"]
    if (run_dir / "results.json").exists():
        log.info("run %s already exists; artifacts are immutable, not overwriting", result["run_id"])
        (out / "LATEST").write_text(result["run_id"], encoding="utf-8")
        return run_dir, False
    run_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result["effects"]).drop(columns=["warnings"], errors="ignore").to_csv(
        run_dir / "effects.csv", index=False)
    pd.DataFrame(result["cuped"]).to_csv(run_dir / "cuped.csv", index=False)
    pd.DataFrame(result["cleaning_log"]).to_csv(run_dir / "cleaning_log.csv", index=False)
    if result["segments"].get("effects"):
        pd.DataFrame(result["segments"]["effects"]).drop(columns=["warnings"], errors="ignore").to_csv(
            run_dir / "segments.csv", index=False)
    write_report(result, run_dir)
    with open(run_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    (out / "LATEST").write_text(result["run_id"], encoding="utf-8")
    return run_dir, True


def write_validation(val: dict, out_dir: str | Path) -> Path:
    """Persist a validation run (JSON + CSV tables + report) under out_dir/<validation_id>/."""
    from .report import write_validation_report

    vdir = Path(out_dir) / val["validation_id"]
    vdir.mkdir(parents=True, exist_ok=True)
    val = to_jsonable(val)
    with open(vdir / "validation.json", "w", encoding="utf-8") as fh:
        json.dump(val, fh, indent=2)
    pd.DataFrame(val["type_one_error"]).to_csv(vdir / "type_one_error.csv", index=False)
    pd.DataFrame(val["power"]).to_csv(vdir / "power.csv", index=False)
    pd.DataFrame([{"looks": r["looks"], "naive": r["naive_peeking"]["rate"],
                   "naive_mc_se": r["naive_peeking"]["mc_se"], "fixed": r["fixed_horizon"]["rate"],
                   "obf": r["alpha_spending"]["rate"], "obf_mc_se": r["alpha_spending"]["mc_se"]}
                  for r in val["peeking"]]).to_csv(vdir / "peeking.csv", index=False)
    write_validation_report(val, vdir)
    (Path(out_dir) / "LATEST").write_text(val["validation_id"], encoding="utf-8")
    return vdir
