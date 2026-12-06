"""Data contract for M5-format snapshots. Errors stop the run (CLI exit 2); warnings are reported."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

SALES_KEYS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
CALENDAR_COLS = ["date", "wm_yr_wk", "weekday", "wday", "month", "year", "d", "event_name_1",
                 "event_type_1", "event_name_2", "event_type_2"]
PRICE_COLS = ["store_id", "item_id", "wm_yr_wk", "sell_price"]
D_COL = re.compile(r"^d_(\d+)$")


class DataContractError(ValueError):
    """Raised when a snapshot cannot support a valid forecast."""


@dataclass
class ContractReport:
    n_series: int
    n_sales_days: int
    n_calendar_days: int
    n_price_rows: int
    first_date: str
    last_sales_date: str
    future_calendar_days: int
    duplicate_series_rows: int
    negative_cells: int
    missing_cells: int
    missing_day_columns: int
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)



def _contract_prefix_mismatch(child: pd.Series, parent: pd.Series) -> np.ndarray:
    """True where the child id does not start with '<parent>_' (row-wise, works on any string dtype)."""
    return np.array([not str(c).startswith(f"{p}_") for c, p in zip(child, parent)], dtype=bool)

def day_columns(sales: pd.DataFrame) -> list[str]:
    """The d_1..d_N columns of a wide M5 sales frame, ordered by day number."""
    cols = [c for c in sales.columns if D_COL.match(str(c))]
    return sorted(cols, key=lambda c: int(D_COL.match(c).group(1)))


def validate_m5(sales: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame) -> ContractReport:
    """Check schema, keys, hierarchy consistency and value ranges of the three M5 files."""
    for name, df, cols in (("sales", sales, SALES_KEYS), ("calendar", calendar, CALENDAR_COLS),
                           ("sell_prices", prices, PRICE_COLS)):
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise DataContractError(f"{name} is missing required columns: {missing}")
        if df.empty:
            raise DataContractError(f"{name} is empty")
    dcols = day_columns(sales)
    if not dcols:
        raise DataContractError("sales has no d_<n> day columns")

    dates = pd.to_datetime(calendar["date"], errors="coerce")
    if dates.isna().any():
        raise DataContractError(f"calendar has {int(dates.isna().sum())} unparseable dates")
    if dates.duplicated().any() or calendar["d"].duplicated().any():
        raise DataContractError("calendar has duplicate dates or duplicate d keys")
    unknown = sorted(set(dcols) - set(calendar["d"].astype(str)), key=lambda c: int(c[2:]))
    if unknown:
        raise DataContractError(f"sales day columns not in calendar: {unknown[:5]}")

    bad_id = (_contract_prefix_mismatch(sales["store_id"], sales["state_id"])
              | _contract_prefix_mismatch(sales["dept_id"], sales["cat_id"])
              | _contract_prefix_mismatch(sales["item_id"], sales["dept_id"]))
    if bad_id.any():
        raise DataContractError(f"{int(bad_id.sum())} sales rows have an inconsistent hierarchy "
                                "(store/state, dept/cat or item/dept prefixes disagree)")

    vals = sales[dcols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if np.isinf(vals).any():
        raise DataContractError("sales contains infinite values")
    price = pd.to_numeric(prices["sell_price"], errors="coerce")
    if price.isna().any() or (price <= 0).any():
        raise DataContractError("sell_price must be a positive number on every row")
    if prices.duplicated(["store_id", "item_id", "wm_yr_wk"]).any():
        raise DataContractError("sell_prices has duplicate (store_id, item_id, wm_yr_wk) keys")
    if not set(prices["wm_yr_wk"]).issubset(set(calendar["wm_yr_wk"])):
        raise DataContractError("sell_prices references weeks that are not in the calendar")

    d_num = np.array([int(c[2:]) for c in dcols])
    missing_days = int((d_num.max() - d_num.min() + 1) - d_num.size)
    cal_d = calendar["d"].astype(str)
    last_d = dcols[-1]
    last_pos = int(np.flatnonzero(cal_d.to_numpy() == last_d)[0])
    future = int(len(calendar) - 1 - last_pos)
    dup = int(sales.duplicated(["id"]).sum())
    neg = int((vals < 0).sum())
    nan = int(np.isnan(vals).sum())

    warnings: list[str] = []
    if dup:
        warnings.append(f"{dup} duplicate series rows (same id) - cleaning keeps the first")
    if neg:
        warnings.append(f"{neg} negative sales cells - cleaning treats them as missing")
    if nan:
        warnings.append(f"{nan} missing sales cells - cleaning imputes them")
    if missing_days:
        warnings.append(f"{missing_days} day columns absent between d_1 and {last_d} - cleaning fills them")
    full = pd.date_range(dates.min(), dates.max(), freq="D")
    if len(full) != len(dates):
        warnings.append(f"calendar has {len(full) - len(dates)} missing dates - cleaning fills them")
    if future == 0:
        warnings.append("calendar has no rows after the last sales day: future calendar features unknown")
    return ContractReport(
        n_series=int(sales["id"].nunique()), n_sales_days=len(dcols), n_calendar_days=len(calendar),
        n_price_rows=len(prices), first_date=str(dates.min().date()),
        last_sales_date=str(dates.iloc[last_pos].date()), future_calendar_days=future,
        duplicate_series_rows=dup, negative_cells=neg, missing_cells=nan, missing_day_columns=missing_days,
        warnings=warnings)
