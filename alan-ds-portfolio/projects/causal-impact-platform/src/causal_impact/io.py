"""Read/write panels as CSV or Parquet."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_panel(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    if p.suffix == ".csv":
        return pd.read_csv(p)
    raise ValueError(f"unsupported file type: {p.suffix} (use .csv or .parquet)")


def write_panel(df: pd.DataFrame, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix == ".parquet":
        df.to_parquet(p, index=False)
    elif p.suffix == ".csv":
        df.to_csv(p, index=False)
    else:
        raise ValueError(f"unsupported file type: {p.suffix}")
    return p
