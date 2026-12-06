"""Read and write the three input tables (facts, sites, events) as CSV files in one folder."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .contracts import DataContractError


def write_inputs(facts: pd.DataFrame, sites: pd.DataFrame, events: pd.DataFrame, out_dir: str | Path,
                 truth: dict | None = None) -> Path:
    """Write facts.csv.gz, sites.csv, events.csv (and truth.json for synthetic data) into out_dir."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    f = facts.copy()
    for c in ("event_ts_utc", "loaded_at"):
        f[c] = f[c].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    f.to_csv(d / "facts.csv.gz", index=False, compression="gzip")
    sites.to_csv(d / "sites.csv", index=False)
    events.to_csv(d / "events.csv", index=False)
    if truth is not None:
        (d / "truth.json").write_text(json.dumps(truth, indent=2, default=str), encoding="utf-8")
    return d


def read_inputs(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the input folder. Timestamps are parsed as UTC; a missing file is a contract error."""
    d = Path(data_dir)
    facts_path = d / "facts.csv.gz" if (d / "facts.csv.gz").exists() else d / "facts.csv"
    for p in (facts_path, d / "sites.csv", d / "events.csv"):
        if not p.exists():
            raise DataContractError(f"missing input file: {p}")
    facts = pd.read_csv(facts_path, dtype={"record_id": str, "site_id": str, "route_type": str})
    for c in ("event_ts_utc", "loaded_at"):
        if c in facts.columns:
            try:
                facts[c] = pd.to_datetime(facts[c], utc=True, format="ISO8601")
            except (ValueError, TypeError) as exc:
                raise DataContractError(f"facts: cannot parse '{c}' as ISO-8601 UTC timestamps") from exc
    sites = pd.read_csv(d / "sites.csv", dtype=str)
    events = pd.read_csv(d / "events.csv", dtype=str)
    return facts, sites, events


def read_truth(data_dir: str | Path) -> dict | None:
    """Return the synthetic truth table when present (never used as a model input)."""
    p = Path(data_dir) / "truth.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
