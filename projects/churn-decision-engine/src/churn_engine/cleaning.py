"""Explicit, counted cleaning of Online Retail II.

`clean_transactions` returns (purchases, returns, log). Every rule is applied in a fixed order and logged
with rows in / affected / out and the gross line value affected, so the report can show exactly what was
removed and why. Raw customer ids never leave this module: they are replaced by a salted hash.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re

import numpy as np
import pandas as pd

from .config import CleaningConfig, DataConfig, PrivacyConfig

log = logging.getLogger("churn_engine")

PURCHASE_COLUMNS = ["invoice", "stock_code", "quantity", "price", "value", "invoice_date", "customer_key",
                    "country"]


def resolve_salt(privacy: PrivacyConfig) -> tuple[str, str]:
    """Salt from the environment if set (production), else the documented demo salt."""
    env = os.environ.get(privacy.salt_env)
    if env:
        return env, "env"
    return privacy.demo_salt, "demo"


def hash_ids(ids: pd.Series, salt: str, n_chars: int = 16) -> pd.Series:
    """Salted SHA-256 pseudonymisation of customer ids (computed once per unique id)."""
    norm = pd.to_numeric(ids, errors="coerce").astype("Int64").astype("string")
    uniq = pd.unique(norm.dropna())
    table = {u: hashlib.sha256(f"{salt}:{u}".encode()).hexdigest()[:n_chars] for u in uniq}
    return norm.map(table).astype("string")


def detect_sheet(df: pd.DataFrame, dates: pd.Series, gap_days: float) -> np.ndarray:
    """Block index per row. Uses a `sheet` column if present, else a backwards jump in InvoiceDate."""
    if "sheet" in df.columns:
        return pd.to_numeric(df["sheet"], errors="coerce").fillna(0).astype(int).to_numpy()
    ns = dates.to_numpy().astype("datetime64[s]").astype("int64")
    running = np.maximum.accumulate(ns)
    jump = (running - ns) > gap_days * 86400
    starts = jump & ~np.r_[False, jump[:-1]]
    return np.cumsum(starts).astype(int)


def is_non_product(codes: pd.Series, cfg: CleaningConfig) -> pd.Series:
    """Postage, fees, manual adjustments, samples, test codes and gift vouchers are not products."""
    s = codes.astype("string").str.strip()
    mask = s.isin(cfg.non_product_codes)
    for pat in cfg.non_product_patterns:
        mask = mask | s.str.contains(pat, regex=True, flags=re.IGNORECASE, na=False)
    return mask.fillna(False).astype(bool)


class _Log:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, step: str, before: pd.DataFrame, mask: pd.Series | np.ndarray, action: str, note: str):
        m = np.asarray(mask, dtype=bool)
        val = (before["_q"].abs() * before["_p"].abs()).to_numpy()
        self.rows.append({"step": len(self.rows) + 1, "rule": step, "action": action,
                          "rows_in": int(len(before)), "rows_affected": int(m.sum()),
                          "rows_out": int(len(before) - (m.sum() if action in ("drop", "exclude", "move")
                                                         else 0)),
                          "gross_value_affected": round(float(np.nansum(val[m])), 2), "note": note})

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def clean_transactions(raw: pd.DataFrame, cleaning: CleaningConfig, privacy: PrivacyConfig,
                       data: DataConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply every cleaning rule in order. Returns (purchases, returns, cleaning_log)."""
    data = data or DataConfig()
    lg = _Log()
    df = raw.copy()
    df["_q"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["_p"] = pd.to_numeric(df["Price"], errors="coerce")
    df["_d"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Invoice"] = df["Invoice"].astype("string").str.strip()
    df["StockCode"] = df["StockCode"].astype("string").str.strip()

    m = (df["_q"].isna() | df["_p"].isna() | df["_d"].isna() | df["Invoice"].isna()).to_numpy()
    lg.add("unparseable_row", df, m, "drop", "Quantity/Price/InvoiceDate/Invoice not parseable")
    df = df.loc[~m]

    block = detect_sheet(df, df["_d"], data.sheet_boundary_gap_days)
    over = np.zeros(len(df), dtype=bool)
    identical = True
    for b in np.unique(block)[1:]:
        prev_max = df["_d"].to_numpy()[block < b].max()
        cur = (block == b) & (df["_d"].to_numpy() <= prev_max)
        if cur.any():
            key = ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Customer ID"]
            later = df.loc[cur, key].astype("string").fillna("NA").value_counts().sort_index()
            cur_min = df["_d"].to_numpy()[cur].min()
            earlier_mask = (block < b) & (df["_d"].to_numpy() >= cur_min)
            earlier = df.loc[earlier_mask, key].astype("string").fillna("NA").value_counts().sort_index()
            identical = identical and later.equals(earlier)
        over |= cur
    lg.add("sheet_overlap", df, over, "drop",
           f"{len(np.unique(block))} source blocks; later-block rows dated inside the previous block's range"
           f" removed (identical copies: {identical})")
    df = df.loc[~over]

    m = df.duplicated(subset=["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price",
                              "Customer ID", "Country"], keep="first").to_numpy()
    lg.add("exact_duplicate", df, m, "drop", "identical on all 8 raw columns; first copy kept")
    df = df.loc[~m]

    canc = df["Invoice"].str.upper().str.startswith("C").fillna(False).to_numpy()
    lg.add("cancellation", df, canc, "move", "Invoice starts with 'C'; kept separately for return-rate")
    cancelled = df.loc[canc]
    df = df.loc[~canc]

    m = df["Invoice"].str.upper().str.startswith("A").fillna(False).to_numpy()
    lg.add("bad_debt_adjustment", df, m, "drop", "Invoice starts with 'A' (accounting adjustment)")
    df = df.loc[~m]

    m = is_non_product(df["StockCode"], cleaning).to_numpy()
    lg.add("non_product_stockcode", df, m, "drop",
           "codes: " + ", ".join(cleaning.non_product_codes) + "; patterns: "
           + ", ".join(cleaning.non_product_patterns))
    df = df.loc[~m]

    m = (df["_q"] <= 0).to_numpy()
    lg.add("non_positive_quantity", df, m, "drop", "Quantity <= 0 on a non-cancellation invoice")
    df = df.loc[~m]

    m = (df["_p"] <= 0).to_numpy()
    lg.add("non_positive_price", df, m, "drop", "Price <= 0 (free samples, write-offs)")
    df = df.loc[~m]

    m = (df["_q"] > cleaning.max_line_quantity).to_numpy()
    lg.add("extreme_quantity", df, m, "drop",
           f"Quantity > {cleaning.max_line_quantity} on one line (bulk errors, mostly cancelled later)")
    df = df.loc[~m]

    m = df["Customer ID"].isna().to_numpy()
    lg.add("missing_customer_id", df, m, "exclude", "no customer id: cannot be modelled per customer")
    df = df.loc[~m]

    country = df["Country"].astype("string").str.strip().fillna("Unknown")
    mapped = country.replace(cleaning.country_map)
    lg.add("country_normalized", df, (mapped != country).to_numpy(), "fix",
           "; ".join(f"{k} -> {v}" for k, v in cleaning.country_map.items()))
    df = df.assign(Country=mapped)

    salt, source = resolve_salt(privacy)
    keys = hash_ids(df["Customer ID"], salt, privacy.hash_chars)
    lg.add("customer_id_pseudonymised", df, np.ones(len(df), dtype=bool), "fix",
           f"salted SHA-256, {privacy.hash_chars} hex chars, salt source: {source}; raw id dropped")
    purchases = pd.DataFrame({
        "invoice": df["Invoice"].to_numpy(), "stock_code": df["StockCode"].to_numpy(),
        "quantity": df["_q"].to_numpy(dtype=float), "price": df["_p"].to_numpy(dtype=float),
        "value": (df["_q"] * df["_p"]).to_numpy(dtype=float), "invoice_date": df["_d"].to_numpy(),
        "customer_key": keys.to_numpy(), "country": df["Country"].to_numpy()})
    purchases = purchases.sort_values(["invoice_date", "invoice"], kind="stable").reset_index(drop=True)

    cm = cancelled["Customer ID"].notna() & ~is_non_product(cancelled["StockCode"], cleaning)
    cancelled = cancelled.loc[cm.to_numpy()]
    returns = pd.DataFrame({
        "invoice": cancelled["Invoice"].to_numpy(),
        "value": (cancelled["_q"].abs() * cancelled["_p"].abs()).to_numpy(dtype=float),
        "invoice_date": cancelled["_d"].to_numpy(),
        "customer_key": hash_ids(cancelled["Customer ID"], salt, privacy.hash_chars).to_numpy()})
    log.info("cleaning: %d raw rows -> %d purchase lines, %d return lines, %d customers",
             len(raw), len(purchases), len(returns), purchases["customer_key"].nunique())
    return purchases, returns.reset_index(drop=True), lg.frame()


def cleaning_summary(raw_rows: int, purchases: pd.DataFrame, log_df: pd.DataFrame) -> dict:
    """Headline numbers for the report and README."""
    excl = log_df.loc[log_df["rule"] == "missing_customer_id"]
    return {"raw_rows": int(raw_rows), "clean_purchase_lines": int(len(purchases)),
            "customers": int(purchases["customer_key"].nunique()),
            "invoices": int(purchases["invoice"].nunique()),
            "rows_without_customer_id_excluded": int(excl["rows_affected"].sum()) if len(excl) else 0,
            "date_min": str(pd.Timestamp(purchases["invoice_date"].min())),
            "date_max": str(pd.Timestamp(purchases["invoice_date"].max()))}
