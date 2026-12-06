"""Explicit, logged cleaning of the raw station-week panel (runs before the data contract).

Rules run in a fixed order and each one counts what it removed:

1. out_of_range_week          week outside [min_week, max_week] or not an integer
2. duplicate_station_week     repeated (station, week) key: keep the FIRST record, drop the rest
3. missing_outcome            outcome is null (the cell cannot contribute to any estimator)
4. nonpositive_eligible_units eligible units <= 0 (cost per unit is undefined)
5. impossible_labor_hours     labour hours < 0, hours per unit > max_hours_per_unit, or a robust
                              within-station z-score of log(hours per unit) above hours_mad_z, where
                              z = (x - median) / (1.4826 * MAD). The absolute bound catches unit errors
                              (minutes logged as hours); the robust z catches station-specific spikes.

Rows are dropped, never imputed: a missing cell is handled by the estimators, an invented one is not.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import CleaningConfig, DataConfig

_clean_log = logging.getLogger("causal_impact.cleaning")

CLEANING_RULES = ("out_of_range_week", "duplicate_station_week", "missing_outcome",
                  "nonpositive_eligible_units", "impossible_labor_hours")


def _hours_flags(df: pd.DataFrame, unit: str, rules: CleaningConfig) -> pd.Series:
    if "labor_hours" not in df.columns or "eligible_units" not in df.columns:
        return pd.Series(False, index=df.index)
    hours = df["labor_hours"].astype(float)
    units = df["eligible_units"].astype(float)
    hpu = hours / units.where(units > 0)
    negative = hours < 0
    absolute = hpu > rules.max_hours_per_unit
    logged = np.log(hpu.where(hpu > 0))
    med = logged.groupby(df[unit]).transform("median")
    mad = (logged - med).abs().groupby(df[unit]).transform("median")
    z = (logged - med) / (1.4826 * mad.where(mad > 0))
    robust = z.abs() > rules.hours_mad_z
    return (negative | absolute | robust).fillna(False).astype(bool)


def clean_panel(df: pd.DataFrame, data: DataConfig, rules: CleaningConfig
                ) -> tuple[pd.DataFrame, list[dict]]:
    """Apply the cleaning rules in order. Returns (clean_df, cleaning_log).

    The log has one entry per rule with ``rows_before``, ``rows_dropped`` and a description, so
    the report can show exactly what changed between the raw input and the analysed panel.
    """
    u, t, y = data.unit, data.time, data.outcome
    missing = [c for c in (u, t, y) if c not in df.columns]
    if missing:  # let the data contract give the authoritative message
        return df.copy(), []
    cur = df.reset_index(drop=True)
    log: list[dict] = []

    def _apply(rule: str, mask: pd.Series, description: str) -> None:
        nonlocal cur
        n = int(mask.sum())
        log.append({"rule": rule, "rows_before": int(len(cur)), "rows_dropped": n,
                    "description": description})
        if n:
            _clean_log.info("cleaning %s: dropped %d rows", rule, n)
            cur = cur.loc[~mask.to_numpy()].reset_index(drop=True)

    week = pd.to_numeric(cur[t], errors="coerce")
    bad_week = week.isna() | (week % 1 != 0) | (week < rules.min_week) | (week > rules.max_week)
    _apply("out_of_range_week", bad_week,
           f"week missing, non-integer or outside [{rules.min_week}, {rules.max_week}]")
    cur[t] = pd.to_numeric(cur[t]).astype("int64")

    _apply("duplicate_station_week", cur.duplicated([u, t], keep="first"),
           "repeated station-week key; first record kept")
    _apply("missing_outcome", cur[y].isna(), f"'{y}' is null")
    if "eligible_units" in cur.columns:
        units = pd.to_numeric(cur["eligible_units"], errors="coerce")
        _apply("nonpositive_eligible_units", units.isna() | (units <= 0),
               "eligible units missing, zero or negative")
    else:
        log.append({"rule": "nonpositive_eligible_units", "rows_before": int(len(cur)),
                    "rows_dropped": 0, "description": "column absent; rule skipped"})
    _apply("impossible_labor_hours", _hours_flags(cur, u, rules),
           f"hours < 0, hours/unit > {rules.max_hours_per_unit}, or within-station robust "
           f"|z| of log(hours/unit) > {rules.hours_mad_z}")
    return cur, log


def cleaning_summary(log: list[dict], rows_in: int, rows_out: int) -> dict:
    """Totals for the report header."""
    return {"rows_in": int(rows_in), "rows_out": int(rows_out),
            "rows_dropped": int(sum(r["rows_dropped"] for r in log)),
            "share_dropped": float((rows_in - rows_out) / rows_in) if rows_in else 0.0}
