"""Data contracts. Errors stop the run (CLI exit code 2); warnings are reported."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

RAW_COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID",
               "Country"]
HILLSTROM_COLUMNS = ["recency", "history_segment", "history", "mens", "womens", "zip_code", "newbie",
                     "channel", "segment", "visit", "conversion", "spend"]


class DataContractError(ValueError):
    """Raised when input data cannot support a valid run."""


@dataclass
class RawContractReport:
    n_rows: int
    date_min: str
    date_max: str
    n_customers: int
    share_missing_customer: float
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def validate_raw_transactions(df: pd.DataFrame) -> RawContractReport:
    """Check the raw Online Retail II schema before cleaning. Dirty rows are allowed; broken schema is not."""
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise DataContractError(f"missing required columns: {missing}")
    if df.empty:
        raise DataContractError("transaction file is empty")
    qty = pd.to_numeric(df["Quantity"], errors="coerce")
    price = pd.to_numeric(df["Price"], errors="coerce")
    dates = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    bad_share = float((qty.isna() | price.isna() | dates.isna()).mean())
    if bad_share > 0.01:
        raise DataContractError(f"{bad_share:.1%} of rows have unparseable Quantity/Price/InvoiceDate")
    warnings = []
    if bad_share > 0:
        warnings.append(f"{bad_share:.3%} rows unparseable; dropped by cleaning")
    span = (dates.max() - dates.min()).days
    if span < 200:
        raise DataContractError(f"only {span} days of history; need >= 200 for 90-day churn snapshots")
    miss = float(df["Customer ID"].isna().mean())
    if miss > 0.5:
        warnings.append(f"{miss:.1%} rows lack a customer id")
    return RawContractReport(n_rows=len(df), date_min=str(dates.min()), date_max=str(dates.max()),
                             n_customers=int(df["Customer ID"].nunique()),
                             share_missing_customer=round(miss, 4), warnings=warnings)


def validate_feature_frame(X: pd.DataFrame, forbidden: list[str]) -> None:
    """Features must be numeric, finite and contain no id/label/time columns (leakage guard)."""
    bad = sorted(set(X.columns) & set(forbidden))
    if bad:
        raise DataContractError(f"forbidden columns used as features: {bad}")
    if any("customer" in c.lower() and "key" in c.lower() for c in X.columns):
        raise DataContractError("customer identifiers may not be features")
    non_num = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if non_num:
        raise DataContractError(f"non-numeric feature columns: {non_num}")
    arr = X.to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        cols = X.columns[~np.isfinite(arr).all(axis=0)].tolist()
        raise DataContractError(f"non-finite feature values in {cols}")


def validate_hillstrom(df: pd.DataFrame, treatment_arm: str, control_arm: str) -> dict:
    """Hillstrom is a randomized email experiment. It is never used as churn labels."""
    missing = [c for c in HILLSTROM_COLUMNS if c not in df.columns]
    if missing:
        raise DataContractError(f"hillstrom: missing columns {missing}")
    arms = set(df["segment"].unique())
    for a in (treatment_arm, control_arm):
        if a not in arms:
            raise DataContractError(f"hillstrom: arm '{a}' not found in segment values {sorted(arms)}")
    for c in ("visit", "conversion"):
        if not set(pd.unique(df[c])) <= {0, 1}:
            raise DataContractError(f"hillstrom: '{c}' must be binary")
    sub = df[df["segment"].isin([treatment_arm, control_arm])]
    share = float((sub["segment"] == treatment_arm).mean())
    return {"n_rows": len(df), "n_used": len(sub), "treated_share": round(share, 4),
            "arms": sorted(arms)}
