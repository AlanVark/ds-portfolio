"""Pickle-free model registry: arrays in .npz (loaded with allow_pickle=False) + metadata in .json.

The version is a content hash of the arrays and metadata, so identical fits get identical versions and
any change produces a new one. ``CHAMPION`` points at the version that passed (or fell back at) the gate.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

VERSION = re.compile(r"^[a-z_]+-[0-9a-f]{12}$")


def model_version(name: str, state: dict[str, np.ndarray], meta: dict) -> str:
    """``<model>-<sha256[:12]>`` over sorted array bytes, shapes and the metadata JSON."""
    h = hashlib.sha256(name.encode())
    for k in sorted(state):
        a = np.ascontiguousarray(state[k])
        h.update(k.encode())
        h.update(str(a.shape).encode() + str(a.dtype).encode())
        h.update(a.tobytes())
    h.update(json.dumps(meta, sort_keys=True, default=str).encode())
    return f"{name}-{h.hexdigest()[:12]}"


def save_model(registry_dir: str | Path, name: str, state: dict[str, np.ndarray], meta: dict,
               champion: bool = True) -> str:
    """Write ``<version>.npz`` + ``<version>.json`` and update ``index.json`` (and ``CHAMPION``)."""
    d = Path(registry_dir)
    d.mkdir(parents=True, exist_ok=True)
    version = model_version(name, state, meta)
    np.savez(d / f"{version}.npz", **{k: np.asarray(v) for k, v in state.items()})
    record = {"version": version, "model": name, "saved_at": datetime.now(timezone.utc).isoformat(
        timespec="seconds"), "arrays": {k: list(np.shape(v)) for k, v in state.items()}, "meta": meta}
    (d / f"{version}.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    idx_path = d / "index.json"
    index = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.exists() else []
    if version not in [r["version"] for r in index]:
        index.append({"version": version, "model": name, "saved_at": record["saved_at"]})
    idx_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    if champion:
        (d / "CHAMPION").write_text(version, encoding="utf-8")
    return version


def load_model(registry_dir: str | Path,
               version: str = "champion") -> tuple[str, dict[str, np.ndarray], dict]:
    """Load (model name, state arrays, metadata); refuses anything that is not plain numeric arrays."""
    d = Path(registry_dir)
    if version == "champion":
        version = (d / "CHAMPION").read_text(encoding="utf-8").strip()
    if not VERSION.match(version):
        raise ValueError(f"invalid model version {version!r}")
    record = json.loads((d / f"{version}.json").read_text(encoding="utf-8"))
    with np.load(d / f"{version}.npz", allow_pickle=False) as z:
        state = {k: z[k] for k in z.files}
    return record["model"], state, record["meta"]
