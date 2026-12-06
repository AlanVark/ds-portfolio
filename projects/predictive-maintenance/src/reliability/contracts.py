"""Data contracts. Errors stop the run (CLI exit code 2); softer issues become cleaning-log entries."""
from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from .config import AI4I_LABEL, AI4I_MODE_COLUMNS

AI4I_RAW_TO_STD = {
    "UDI": "udi", "Product ID": "product_id", "Type": "type",
    "Air temperature [K]": "air_temp_k", "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rpm", "Torque [Nm]": "torque_nm", "Tool wear [min]": "tool_wear_min",
    "Machine failure": AI4I_LABEL, "TWF": "twf", "HDF": "hdf", "PWF": "pwf", "OSF": "osf", "RNF": "rnf",
}
AI4I_REQUIRED = list(AI4I_RAW_TO_STD.values())
AI4I_TYPES = ("L", "M", "H")
CMAPSS_SETTINGS = ["op1", "op2", "op3"]
CMAPSS_SENSORS = [f"s{i}" for i in range(1, 22)]
CMAPSS_COLUMNS = ["unit", "cycle", *CMAPSS_SETTINGS, *CMAPSS_SENSORS]


class DataContractError(ValueError):
    """Raised when input data cannot support a valid model or evaluation."""


def _require(df: pd.DataFrame, cols: Iterable[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise DataContractError(f"{name}: missing required columns {missing}")
    if df.empty:
        raise DataContractError(f"{name}: table is empty")


def validate_ai4i(df: pd.DataFrame) -> dict:
    """Hard checks on the standardised AI4I table. Returns summary counts."""
    _require(df, AI4I_REQUIRED, "ai4i")
    for c in [AI4I_LABEL, *AI4I_MODE_COLUMNS]:
        vals = set(pd.unique(df[c].dropna()))
        if not vals <= {0, 1}:
            raise DataContractError(f"ai4i: '{c}' must be binary 0/1, found {sorted(vals)[:5]}")
    types = set(pd.unique(df["type"].dropna()))
    if not types <= set(AI4I_TYPES):
        raise DataContractError(f"ai4i: unknown product types {sorted(types - set(AI4I_TYPES))}")
    if int(df[AI4I_LABEL].sum()) == 0:
        raise DataContractError("ai4i: no failures in the data; nothing to learn")
    return {"rows": int(len(df)), "failures": int(df[AI4I_LABEL].sum()),
            "failure_rate": float(df[AI4I_LABEL].mean())}


def assert_no_label_leakage(features: Iterable[str], forbidden: Iterable[str], label: str) -> None:
    """Fail loudly if the label or any of its components (failure-mode flags) is used as a feature."""
    bad = sorted(set(features) & {label, *forbidden})
    if bad:
        raise DataContractError(f"label leakage: features include label components {bad}")


def validate_cmapss(df: pd.DataFrame, name: str, run_to_failure: bool) -> dict:
    """Hard checks on a C-MAPSS table (train: run to failure; test: truncated)."""
    _require(df, ["unit", "cycle", *CMAPSS_SENSORS], name)
    if (df["cycle"] < 1).any():
        raise DataContractError(f"{name}: cycles must start at 1")
    if df["unit"].isna().any() or df["cycle"].isna().any():
        raise DataContractError(f"{name}: unit/cycle keys may not be null")
    n_units = int(df["unit"].nunique())
    if run_to_failure and n_units < 5:
        raise DataContractError(f"{name}: need at least 5 run-to-failure engines, got {n_units}")
    return {"rows": int(len(df)), "units": n_units,
            "max_cycle": int(df["cycle"].max()), "run_to_failure": run_to_failure}


def validate_rul_truth(rul: pd.Series, test: pd.DataFrame) -> None:
    """The truth vector must have exactly one non-negative value per test engine."""
    if len(rul) != test["unit"].nunique():
        raise DataContractError(
            f"RUL truth has {len(rul)} rows but the test set has {test['unit'].nunique()} engines")
    if (rul < 0).any():
        raise DataContractError("RUL truth must be non-negative")
