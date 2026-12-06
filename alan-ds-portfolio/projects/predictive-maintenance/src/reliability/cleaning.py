"""Explicit, counted cleaning rules. Every function returns (clean frame, cleaning log rows)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import AI4I_MODE_COLUMNS, AI4IConfig, CMAPSSConfig
from .contracts import CMAPSS_SENSORS, CMAPSS_SETTINGS, DataContractError

KELVIN_OFFSET = 273.15
_AI4I_NUMERIC = ["air_temp_k", "process_temp_k", "rpm", "torque_nm", "tool_wear_min"]


def _entry(table: str, rule: str, rows: int, action: str, detail: str = "") -> dict:
    return {"table": table, "rule": rule, "rows": int(rows), "action": action, "detail": detail}


def kelvin_to_celsius(k):
    """Kelvin to degrees Celsius (exact offset 273.15)."""
    return np.asarray(k, float) - KELVIN_OFFSET


def celsius_to_kelvin(c):
    """Degrees Celsius to Kelvin (exact offset 273.15)."""
    return np.asarray(c, float) + KELVIN_OFFSET


def clean_ai4i(df: pd.DataFrame, cfg: AI4IConfig) -> tuple[pd.DataFrame, list[dict]]:
    """Clean the AI4I table. Rules (in order) are logged with row counts even when the count is zero."""
    t = "ai4i"
    log: list[dict] = []
    out = df.copy()
    n0 = len(out)

    miss = out[["udi", "type", *_AI4I_NUMERIC, cfg.label]].isna().any(axis=1)
    out = out[~miss]
    log.append(_entry(t, "missing_values", int(miss.sum()), "dropped",
                      "row lacks a sensor reading, type, id or label"))

    dup_full = out.duplicated()
    dup_id = out.duplicated(subset=["udi"]) & ~dup_full
    out = out[~(dup_full | dup_id)]
    log.append(_entry(t, "duplicate_rows", int(dup_full.sum()), "dropped", "exact duplicate rows"))
    log.append(_entry(t, "duplicate_udi", int(dup_id.sum()), "dropped (kept first)",
                      "same UDI with conflicting values"))

    order = out["udi"].to_numpy()
    displaced = int((order[1:] < order[:-1]).sum()) if len(order) > 1 else 0
    out = out.sort_values("udi", kind="stable")
    log.append(_entry(t, "out_of_order_udi", displaced, "re-sorted", "UDI is the time order of processes"))

    # Unit inference: temperatures below 100 cannot be Kelvin in this process; treat as deg C.
    for col in ("air_temp_k", "process_temp_k"):
        cel = out[col] < 100
        out[col] = np.where(cel, celsius_to_kelvin(out[col]), out[col])
        log.append(_entry(t, f"unit_inferred_celsius:{col}", int(cel.sum()), "converted C->K",
                          "values < 100 interpreted as deg C"))

    for col in _AI4I_NUMERIC:
        r = cfg.ranges[col]
        bad = (out[col] < r.lo) | (out[col] > r.hi)
        out = out[~bad]
        log.append(_entry(t, f"range:{col}", int(bad.sum()), "dropped", f"outside [{r.lo}, {r.hi}]"))

    out["air_temp_c"] = kelvin_to_celsius(out["air_temp_k"])
    out["process_temp_c"] = kelvin_to_celsius(out["process_temp_k"])
    log.append(_entry(t, "unit_conversion_K_to_C", len(out), "derived",
                      "air/process temperature in deg C = K - 273.15 (differences unchanged)"))

    modes = out[list(AI4I_MODE_COLUMNS)].sum(axis=1)
    fail = out[cfg.label] == 1
    log.append(_entry(t, "label_failure_without_mode", int((fail & (modes == 0)).sum()), "kept (label wins)",
                      "Machine failure = 1 but no TWF/HDF/PWF/OSF/RNF flag"))
    log.append(_entry(t, "label_mode_without_failure", int((~fail & (modes > 0)).sum()), "kept (label wins)",
                      "a mode flag (documented RNF quirk) is set but Machine failure = 0"))
    log.append(_entry(t, "label_rnf_random_failures", int(out["rnf"].sum()), "kept, flagged",
                      "RNF = documented 0.1% random failures; not predictable from sensors"))
    log.append(_entry(t, "label_columns_excluded_from_features", len(AI4I_MODE_COLUMNS), "excluded",
                      "TWF/HDF/PWF/OSF/RNF are components of the label (leakage)"))
    if out.empty:
        raise DataContractError("ai4i: no rows left after cleaning")
    log.append(_entry(t, "rows_kept", len(out), "kept", f"of {n0}"))
    return out.reset_index(drop=True), log


def _cm_sort_dedupe(df: pd.DataFrame, table: str, log: list[dict]) -> pd.DataFrame:
    dup = df.duplicated(subset=["unit", "cycle"])
    df = df[~dup]
    log.append(_entry(table, "duplicate_unit_cycle", int(dup.sum()), "dropped (kept first)"))
    c = df["cycle"].to_numpy()
    same = df["unit"].to_numpy()[1:] == df["unit"].to_numpy()[:-1]
    displaced = int(((c[1:] < c[:-1]) & same).sum())
    df = df.sort_values(["unit", "cycle"], kind="stable").reset_index(drop=True)
    log.append(_entry(table, "out_of_order_cycles", displaced, "re-sorted within unit"))
    gaps = df.groupby("unit")["cycle"].diff().fillna(1)
    log.append(_entry(table, "cycle_gaps", int((gaps > 1).sum()), "kept, logged",
                      "features use rows that exist; no rows invented"))
    return df


def nzv_sensors(train: pd.DataFrame, freq_ratio: float, unique_pct: float) -> tuple[list[str], list[str]]:
    """Split sensors into (kept, dropped) using TRAIN only.

    Dropped = zero variance, or near-zero variance in the caret sense: the most common value is more than
    `freq_ratio` times as frequent as the second most common AND distinct values are < `unique_pct` %.
    """
    kept, dropped = [], []
    for s in CMAPSS_SENSORS:
        vc = train[s].value_counts()
        if len(vc) <= 1:
            dropped.append(s)
            continue
        ratio = float(vc.iloc[0] / vc.iloc[1])
        pct = 100.0 * len(vc) / len(train)
        (dropped if (ratio > freq_ratio and pct < unique_pct) else kept).append(s)
    return kept, dropped


def envelope_bounds(train: pd.DataFrame, sensors: list[str], margin: float) -> dict[str, tuple[float, float]]:
    """Plausibility envelope per sensor: train [min, max] widened by `margin` x range (train only).

    Deliberately wide: it catches gross sensor faults (zeros, spikes, wrong units) without touching the
    end-of-life degradation that the RUL model needs.
    """
    out = {}
    for s in sensors:
        lo, hi = float(train[s].min()), float(train[s].max())
        pad = margin * max(hi - lo, 1e-9)
        out[s] = (lo - pad, hi + pad)
    return out


def robust_bounds(train: pd.DataFrame, sensors: list[str], k: float) -> dict[str, tuple[float, float]]:
    """median +- k * 1.4826 * MAD per sensor, fit on training rows only."""
    out = {}
    for s in sensors:
        x = train[s].astype(float)
        med = float(x.median())
        mad = float((x - med).abs().median()) * 1.4826
        mad = mad if mad > 0 else float(x.std(ddof=0)) or 1.0
        out[s] = (med - k * mad, med + k * mad)
    return out


def _cm_fill(df: pd.DataFrame, sensors: list[str], medians: dict, bounds: dict, table: str,
             log: list[dict]) -> pd.DataFrame:
    df = df.copy()
    n_range = 0
    for s in sensors:
        lo, hi = bounds[s]
        bad = (df[s] < lo) | (df[s] > hi)
        n_range += int(bad.sum())
        df[s] = df[s].mask(bad)
    log.append(_entry(table, "range_check_sensors", n_range, "set missing, then forward-filled",
                      "outside the train plausibility envelope"))
    n_missing = int(df[sensors].isna().sum().sum())
    df[sensors] = df.groupby("unit")[sensors].ffill()
    left = df[sensors].isna()
    n_left = int(left.sum().sum())
    df[sensors] = df[sensors].fillna(value=medians)
    log.append(_entry(table, "missing_readings", n_missing, "forward-filled within engine (past only)",
                      f"{n_left} leading gaps filled with the train median (never back-filled)"))
    return df


def clean_cmapss(train: pd.DataFrame, test: pd.DataFrame, cfg: CMAPSSConfig) -> dict:
    """Clean train and test with rules fit on train only. Returns frames, sensors, bounds and the log."""
    log: list[dict] = []
    tr = _cm_sort_dedupe(train.copy(), "cmapss_train", log)
    te = _cm_sort_dedupe(test.copy(), "cmapss_test", log)
    starts = tr.groupby("unit")["cycle"].min()
    if (starts != 1).any():
        log.append(_entry("cmapss_train", "engine_not_starting_at_cycle_1", int((starts != 1).sum()),
                          "kept, logged"))
    kept, dropped = nzv_sensors(tr, cfg.nzv_freq_ratio, cfg.nzv_unique_pct)
    log.append(_entry("cmapss", "near_zero_variance_sensors", len(dropped), "dropped columns",
                      ", ".join(dropped)))
    if cfg.drop_settings:
        log.append(_entry("cmapss", "operating_settings", len(CMAPSS_SETTINGS), "dropped columns",
                          "FD001 has a single operating condition; settings are noise"))
    if not kept:
        raise DataContractError("cmapss: every sensor is near-constant")
    bounds = envelope_bounds(tr, kept, cfg.range_margin)
    mad = robust_bounds(tr, kept, cfg.range_mad_k)
    n_mad = int(sum(((tr[s] < lo) | (tr[s] > hi)).sum() for s, (lo, hi) in mad.items()))
    log.append(_entry("cmapss_train", "diagnostic_mad_rule_would_flag", n_mad, "NOT applied",
                      f"median +- {cfg.range_mad_k}*MAD would remove end-of-life degradation readings"))
    medians = {s: float(tr[s].median()) for s in kept}
    tr = _cm_fill(tr, kept, medians, bounds, "cmapss_train", log)
    te = _cm_fill(te, kept, medians, bounds, "cmapss_test", log)
    cols = ["unit", "cycle", *kept] if cfg.drop_settings else ["unit", "cycle", *CMAPSS_SETTINGS, *kept]
    return {"train": tr[cols].reset_index(drop=True), "test": te[cols].reset_index(drop=True),
            "sensors": kept, "dropped": dropped, "bounds": bounds, "log": log}
