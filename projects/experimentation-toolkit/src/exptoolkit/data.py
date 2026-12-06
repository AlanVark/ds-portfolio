"""Loading, explicit cleaning (every rule counted) and the data contract for unit-level experiment data."""
from __future__ import annotations

import hashlib
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import AnalysisConfig

log = logging.getLogger("exptoolkit")


class DataContractError(ValueError):
    """Raised when the data cannot support a valid analysis (CLI exit code 2)."""


@dataclass
class ContractReport:
    n_rows: int
    arms: dict
    missing_outcome_rate_by_arm: dict
    warnings: list = field(default_factory=list)

    def as_dict(self) -> dict:
        """Plain dict."""
        return asdict(self)


def load_experiment_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV (optionally gzipped). No network access: the file must already exist locally."""
    p = Path(path)
    if not p.exists():
        raise DataContractError(f"data file not found: {p} (run scripts/download_data.py or pass --data)")
    return pd.read_csv(p)


def data_fingerprint(df: pd.DataFrame) -> str:
    """sha256 of the row-wise pandas hash: identical content gives an identical fingerprint."""
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()).hexdigest()


def _required_columns(cfg: AnalysisConfig) -> list[str]:
    cols = [cfg.arm_column, *[m.name for m in cfg.metrics]]
    if cfg.pre_covariate:
        cols.append(cfg.pre_covariate)
    return cols


def clean_experiment(df: pd.DataFrame, cfg: AnalysisConfig) -> tuple[pd.DataFrame, list[dict]]:
    """Apply explicit cleaning rules; return (clean_df, cleaning_log).

    Each log entry: rule, rows affected, action (dropped / fixed / flagged / derived / kept).
    """
    missing = [c for c in _required_columns(cfg) if c not in df.columns]
    if missing:
        raise DataContractError(f"missing required columns: {missing}")
    out = df.copy()
    entries: list[dict] = []

    def note(rule: str, rows: int, action: str, detail: str = "") -> None:
        entries.append({"rule": rule, "rows": int(rows), "action": action, "detail": detail})
        log.info("cleaning %-38s %7d rows %s", rule, rows, action)

    entries.append({"rule": "input rows", "rows": int(len(out)), "action": "-", "detail": ""})
    arm = out[cfg.arm_column].astype("string")
    stripped = arm.str.strip()
    note("arm label whitespace", int((arm != stripped).fillna(False).sum()), "fixed")
    out[cfg.arm_column] = stripped
    valid_arms = [cfg.control_arm, *cfg.treatment_arms]
    bad_arm = ~out[cfg.arm_column].isin(valid_arms).fillna(False).astype(bool)
    note("arm missing or not in config", int(bad_arm.sum()), "dropped",
         f"allowed: {', '.join(valid_arms)}")
    out = out.loc[~bad_arm].copy()

    metric_cols = [m.name for m in cfg.metrics]
    for m in cfg.metrics:
        out[m.name] = pd.to_numeric(out[m.name], errors="coerce")
    miss = out[metric_cols].isna().any(axis=1)
    note("missing or non-numeric outcome", int(miss.sum()), "dropped",
         "complete-case; per-arm missing rates are checked by the contract")
    out = out.loc[~miss].copy()

    for m in cfg.metrics:
        if m.type == "binary":
            bad = ~out[m.name].isin([0, 1])
            note(f"{m.name} not in {{0, 1}}", int(bad.sum()), "dropped")
        else:
            bad = out[m.name] < 0
            note(f"{m.name} negative", int(bad.sum()), "dropped")
        out = out.loc[~bad].copy()

    if {"visit", "conversion"} <= set(metric_cols):
        bad = (out["conversion"] == 1) & (out["visit"] == 0)
        note("conversion without visit", int(bad.sum()), "dropped", "funnel inconsistency")
        out = out.loc[~bad].copy()
    if {"conversion", "spend"} <= set(metric_cols):
        bad = (out["spend"] > 0) & (out["conversion"] == 0)
        note("spend > 0 without conversion", int(bad.sum()), "dropped", "funnel inconsistency")
        out = out.loc[~bad].copy()
        zero = (out["spend"] == 0) & (out["conversion"] == 1)
        note("conversion with zero spend", int(zero.sum()), "flagged", "kept; plausible (free item/credit)")

    if cfg.pre_covariate:
        x = pd.to_numeric(out[cfg.pre_covariate], errors="coerce")
        bad = x.isna() | (x < 0)
        note(f"{cfg.pre_covariate} missing or negative", int(bad.sum()), "dropped",
             "pre-treatment covariate")
        out = out.loc[~bad].copy()
        out[cfg.pre_covariate] = x.loc[~bad].astype(float)

    dup = int(out.duplicated().sum())
    note("identical rows", dup, "kept",
         "no customer key in the data, so identical rows are plausibly distinct customers")

    derive = cfg.segment_column and cfg.segment_column not in out.columns
    if derive and {"mens", "womens"} <= set(out.columns):
        mens = pd.to_numeric(out["mens"], errors="coerce").fillna(0).astype(int)
        womens = pd.to_numeric(out["womens"], errors="coerce").fillna(0).astype(int)
        seg = np.select([(mens == 1) & (womens == 1), mens == 1, womens == 1],
                        ["both", "mens_only", "womens_only"], default="neither")
        out[cfg.segment_column] = seg
        note(f"{cfg.segment_column} derived from mens/womens", int(len(out)), "derived",
             "pre-treatment purchase history (past 12 months)")

    entries.append({"rule": "output rows", "rows": int(len(out)), "action": "-", "detail": ""})
    return out.reset_index(drop=True), entries


def validate_experiment(raw: pd.DataFrame, clean: pd.DataFrame, cfg: AnalysisConfig) -> ContractReport:
    """Contract on cleaned data. Errors stop the run; warnings are reported in the results."""
    if len(clean) < cfg.min_rows:
        raise DataContractError(f"only {len(clean)} usable rows after cleaning (min_rows={cfg.min_rows})")
    arms = [cfg.control_arm, *cfg.treatment_arms]
    counts = clean[cfg.arm_column].value_counts()
    absent = [a for a in arms if counts.get(a, 0) < 2]
    if absent:
        raise DataContractError(f"arms with fewer than 2 rows: {absent}")
    for m in cfg.metrics:
        if clean[m.name].nunique() < 2:
            raise DataContractError(f"metric '{m.name}' is constant after cleaning")
    warnings: list[str] = []
    metric_cols = [m.name for m in cfg.metrics]
    raw_arm = raw[cfg.arm_column].astype("string").str.strip()
    miss_rate = {}
    for a in arms:
        sub = raw.loc[(raw_arm == a).fillna(False).astype(bool), metric_cols]
        miss_rate[a] = float(sub.apply(pd.to_numeric, errors="coerce").isna().any(axis=1).mean()) \
            if len(sub) else 0.0
    rates = list(miss_rate.values())
    if max(rates) - min(rates) > 0.02:
        warnings.append(f"differential missingness across arms ({min(rates):.1%} to {max(rates):.1%}): "
                        "complete-case estimates may be biased")
    if cfg.segment_column and cfg.segment_column not in clean.columns:
        warnings.append(f"segment column '{cfg.segment_column}' unavailable; heterogeneity skipped")
    return ContractReport(n_rows=int(len(clean)), arms={a: int(counts.get(a, 0)) for a in arms},
                          missing_outcome_rate_by_arm=miss_rate, warnings=warnings)
