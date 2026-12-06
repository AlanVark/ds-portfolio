"""Data contract for station-week panels. Errors stop the run; warnings are reported."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .config import DataConfig, EstimationConfig


class DataContractError(ValueError):
    """Raised when input data cannot support a valid estimate."""


@dataclass
class ContractReport:
    n_rows: int
    n_units: int
    n_periods: int
    n_treated_units: int
    n_never_treated: int
    missing_unit_periods: int
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def validate_panel(df: pd.DataFrame, data: DataConfig, est: EstimationConfig) -> ContractReport:
    u, t, d, y = data.unit, data.time, data.treatment, data.outcome
    required = [u, t, d, y, *data.covariates] + ([data.segment] if data.segment else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataContractError(f"missing required columns: {missing}")
    if df.empty:
        raise DataContractError("panel is empty")

    if not pd.api.types.is_numeric_dtype(df[t]) or (df[t] % 1 != 0).any():
        raise DataContractError(f"'{t}' must be integer-valued")
    dup = df.duplicated([u, t])
    if dup.any():
        raise DataContractError(f"{int(dup.sum())} duplicate {u}-{t} rows; keys must be unique")

    starts = df.groupby(u)[d].nunique(dropna=False)
    if (starts > 1).any():
        bad = starts[starts > 1].index[:5].tolist()
        raise DataContractError(f"'{d}' must be constant within each unit; inconsistent: {bad}")

    tmin, tmax = int(df[t].min()), int(df[t].max())
    g = df.groupby(u)[d].first()
    treated = g.dropna()
    if ((treated <= tmin) | (treated > tmax)).any():
        raise DataContractError(
            f"treatment starts must fall in ({tmin}, {tmax}] so every cohort has a pre-period"
        )
    if treated.empty:
        raise DataContractError("no treated units")
    n_never = int(g.isna().sum())
    if est.control_group == "never_treated" and n_never == 0:
        raise DataContractError("control_group=never_treated but no never-treated units exist")
    if est.control_group == "not_yet_treated" and n_never == 0 and treated.nunique() < 2:
        raise DataContractError("no valid not-yet-treated comparisons: single cohort, no never-treated")

    if not np.isfinite(df[y].dropna()).all():
        raise DataContractError(f"'{y}' contains infinite values")
    for col in ("labor_hours", "eligible_units", "cost"):
        if col in df.columns and (df[col] < 0).any():
            raise DataContractError(f"'{col}' must be non-negative")

    warnings: list[str] = []
    n_units = df[u].nunique()
    n_periods = tmax - tmin + 1
    missing_cells = n_units * n_periods - len(df)
    if missing_cells:
        warnings.append(f"{missing_cells} missing unit-periods ({missing_cells / (n_units * n_periods):.1%})")
    if df[y].isna().any():
        warnings.append(f"{int(df[y].isna().sum())} null outcome values")
    if n_never < est.min_controls_per_cell and est.control_group == "never_treated":
        warnings.append(f"only {n_never} never-treated units; intervals will be wide")

    return ContractReport(
        n_rows=len(df),
        n_units=int(n_units),
        n_periods=int(n_periods),
        n_treated_units=int(treated.size),
        n_never_treated=n_never,
        missing_unit_periods=int(missing_cells),
        warnings=warnings,
    )


def pre_period_baseline(df: pd.DataFrame, data: DataConfig) -> pd.DataFrame:
    """Per-unit covariate means using only weeks before the FIRST adoption in the panel.

    Using a common pre-period for every unit guarantees no covariate is post-treatment.
    """
    first = df[data.treatment].min()
    pre = df[df[data.time] < first]
    if pre.empty:
        raise DataContractError("no pre-period rows before the first adoption week")
    return pre.groupby(data.unit)[data.covariates].mean()
