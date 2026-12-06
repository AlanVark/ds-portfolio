"""Readers for raw transactions (csv, csv.gz, xlsx with both sheets) and the Hillstrom csv."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .contracts import DataContractError

_RAW_DTYPES = {"Invoice": "string", "StockCode": "string", "Description": "string", "Country": "string"}


def read_transactions(path: str | Path) -> pd.DataFrame:
    """Read Online Retail II. For .xlsx both sheets are concatenated in order and tagged with `sheet`."""
    p = Path(path)
    if not p.exists():
        raise DataContractError(f"transaction file not found: {p} (run scripts/download_data.py)")
    name = p.name.lower()
    if name.endswith(".xlsx"):
        sheets = pd.read_excel(p, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
        parts = [s.assign(sheet=i) for i, s in enumerate(sheets.values())]
        df = pd.concat(parts, ignore_index=True)
    elif name.endswith(".csv") or name.endswith(".csv.gz"):
        df = pd.read_csv(p, dtype=_RAW_DTYPES)
    else:
        raise DataContractError(f"unsupported transaction file type: {p.name}")
    for c in ("Invoice", "StockCode", "Country", "Description"):
        if c in df.columns:
            df[c] = df[c].astype("string")
    return df


def read_hillstrom(path: str | Path) -> pd.DataFrame:
    """Read the Hillstrom MineThatData email experiment csv."""
    p = Path(path)
    if not p.exists():
        raise DataContractError(f"hillstrom file not found: {p} (run scripts/download_data.py)")
    return pd.read_csv(p)
