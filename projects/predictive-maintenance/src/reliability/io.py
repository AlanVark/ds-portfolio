"""Loading of the two public datasets (standardised column names). No network access here."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .contracts import AI4I_RAW_TO_STD, CMAPSS_COLUMNS, DataContractError

AI4I_REL = Path("ai4i2020") / "ai4i2020.csv"
CMAPSS_REL = Path("cmapss")


def file_sha256(path: str | Path) -> str:
    """sha256 of a file, streamed."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def standardise_ai4i(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename the UCI column headers to snake_case; already-standard frames pass through."""
    df = raw.rename(columns={k: v for k, v in AI4I_RAW_TO_STD.items() if k in raw.columns})
    df["type"] = df["type"].astype(str)
    return df


def load_ai4i(path: str | Path) -> pd.DataFrame:
    """Read the AI4I 2020 CSV (10,000 rows, 14 columns)."""
    path = Path(path)
    if not path.exists():
        raise DataContractError(f"AI4I file not found: {path} (run scripts/download_data.py)")
    return standardise_ai4i(pd.read_csv(path))


def read_cmapss_table(path: str | Path) -> pd.DataFrame:
    """Read one whitespace-separated C-MAPSS file into the 26 standard columns."""
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, : len(CMAPSS_COLUMNS)]
    if df.shape[1] != len(CMAPSS_COLUMNS):
        raise DataContractError(f"{path}: expected {len(CMAPSS_COLUMNS)} columns, got {df.shape[1]}")
    df.columns = CMAPSS_COLUMNS
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


def load_cmapss(folder: str | Path, subset: str = "FD001") -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Return (train, test, rul_truth) where rul_truth is indexed by test unit id (1..N)."""
    folder = Path(folder)
    paths = [folder / f"{p}_{subset}.txt" for p in ("train", "test", "RUL")]
    for p in paths:
        if not p.exists():
            raise DataContractError(f"C-MAPSS file not found: {p} (run scripts/download_data.py)")
    train = read_cmapss_table(paths[0])
    test = read_cmapss_table(paths[1])
    rul = pd.read_csv(paths[2], sep=r"\s+", header=None).iloc[:, 0].astype(int)
    rul.index = pd.Index(sorted(test["unit"].unique())[: len(rul)], name="unit")
    rul.name = "rul_true"
    return train, test, rul


def load_all(data_dir: str | Path) -> dict:
    """Load both datasets from a directory laid out as data/raw (ai4i2020/, cmapss/)."""
    data_dir = Path(data_dir)
    ai4i_path = data_dir / AI4I_REL
    train, test, rul = load_cmapss(data_dir / CMAPSS_REL)
    hashes = {"ai4i": file_sha256(ai4i_path)}
    for p in ("train", "test", "RUL"):
        hashes[f"cmapss_{p}"] = file_sha256(data_dir / CMAPSS_REL / f"{p}_FD001.txt")
    return {"ai4i": load_ai4i(ai4i_path), "cm_train": train, "cm_test": test, "cm_rul": rul,
            "hashes": hashes, "source": "real"}
