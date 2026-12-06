"""Read and write the three M5 files and convert the wide sales table to a long item-day table.

Works on the real Kaggle M5 files (``sales_train_evaluation.csv``, ``calendar.csv``,
``sell_prices.csv``) and on the synthetic snapshot, which uses the same schema.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DataConfig
from .contracts import SALES_KEYS, DataContractError, day_columns

log = logging.getLogger("demand_forecast")


def write_m5(sales: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame, out_dir: str | Path,
             data: DataConfig | None = None) -> Path:
    """Write a snapshot directory in the exact M5 file layout."""
    data = data or DataConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sales.to_csv(out / data.sales_file, index=False)
    calendar.to_csv(out / data.calendar_file, index=False)
    prices.to_csv(out / data.prices_file, index=False)
    return out


def read_m5(data_dir: str | Path, data: DataConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read sales/calendar/prices, optionally keeping only some stores and items per store."""
    d = Path(data_dir)
    paths = [d / data.sales_file, d / data.calendar_file, d / data.prices_file]
    absent = [str(p) for p in paths if not p.exists()]
    if absent:
        raise DataContractError(f"snapshot files not found: {absent}")
    sales = pd.read_csv(paths[0])
    calendar = pd.read_csv(paths[1])
    prices = pd.read_csv(paths[2])
    if data.stores:
        sales = sales[sales["store_id"].isin(data.stores)]
        prices = prices[prices["store_id"].isin(data.stores)]
        if sales.empty:
            raise DataContractError(f"no sales rows for stores {data.stores}")
    if data.max_items_per_store:
        keep = sales.groupby("store_id", sort=False).head(data.max_items_per_store)["id"]
        sales = sales[sales["id"].isin(keep)]
    log.info("read snapshot %s: %d series, %d calendar rows, %d price rows", d, len(sales), len(calendar),
             len(prices))
    return sales.reset_index(drop=True), calendar.reset_index(drop=True), prices.reset_index(drop=True)


def m5_to_long(sales: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Melt wide d_1..d_N sales to one row per item-day, attach the date and the weekly sell price.

    Missing day columns stay missing (no row); duplicates and negatives are left for the cleaning step,
    which counts and fixes them.
    """
    dcols = day_columns(sales)
    vals = sales[dcols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    n_s, n_d = vals.shape
    cal = calendar[["d", "date", "wm_yr_wk"]].copy()
    cal["date"] = pd.to_datetime(cal["date"])
    by_d = cal.set_index("d")
    long = pd.DataFrame({k: np.repeat(sales[k].astype(str).to_numpy(), n_d) for k in SALES_KEYS})
    long["d"] = np.tile(np.array(dcols, dtype=object), n_s)
    long["date"] = np.tile(by_d.loc[dcols, "date"].to_numpy(), n_s)
    long["wm_yr_wk"] = np.tile(by_d.loc[dcols, "wm_yr_wk"].to_numpy(), n_s)
    long["sales"] = vals.ravel()
    p = prices[["store_id", "item_id", "wm_yr_wk", "sell_price"]].copy()
    p["store_id"] = p["store_id"].astype(str)
    p["item_id"] = p["item_id"].astype(str)
    long = long.merge(p, on=["store_id", "item_id", "wm_yr_wk"], how="left", validate="many_to_one")
    return long
