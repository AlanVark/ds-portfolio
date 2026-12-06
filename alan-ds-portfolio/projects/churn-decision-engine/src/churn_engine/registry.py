"""Model registry on plain files: <name>.json (metadata) + <name>.npz (arrays). No pickle anywhere;
arrays are loaded with allow_pickle=False and verified against the sha256 stored in the json."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .calibration import Calibrator
from .models import MODEL_KINDS


class RegistryError(RuntimeError):
    """Raised when a registered artifact is missing, tampered with or incompatible."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_artifact(obj, directory: str | Path, name: str, extra: dict | None = None) -> Path:
    """Write obj.to_payload() as json + npz and return the json path."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    meta, arrays = obj.to_payload()
    npz = d / f"{name}.npz"
    with open(npz, "wb") as fh:
        np.savez(fh, **{k: np.asarray(v) for k, v in arrays.items()})
    doc = {"name": name, "meta": meta, "arrays_file": npz.name, "arrays_sha256": _sha(npz),
           **(extra or {})}
    js = d / f"{name}.json"
    js.write_text(json.dumps(doc, indent=2, default=float), encoding="utf-8")
    return js


def load_artifact(directory: str | Path, name: str):
    """Load and verify a registered model or calibrator."""
    d = Path(directory)
    js = d / f"{name}.json"
    if not js.exists():
        raise RegistryError(f"no registered artifact '{name}' in {d}")
    doc = json.loads(js.read_text(encoding="utf-8"))
    npz = d / doc["arrays_file"]
    if not npz.exists() or _sha(npz) != doc["arrays_sha256"]:
        raise RegistryError(f"array file for '{name}' is missing or its sha256 does not match")
    with np.load(npz, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    kind = doc["meta"]["kind"]
    if kind == "calibrator":
        return Calibrator.from_payload(doc["meta"], arrays)
    if kind not in MODEL_KINDS:
        raise RegistryError(f"unknown model kind '{kind}'")
    return MODEL_KINDS[kind].from_payload(doc["meta"], arrays)


def read_manifest(directory: str | Path) -> dict:
    """The registry manifest written by the pipeline (champion name, feature list, encoder, metrics)."""
    p = Path(directory) / "registry.json"
    if not p.exists():
        raise RegistryError(f"no registry.json in {directory}")
    return json.loads(p.read_text(encoding="utf-8"))
