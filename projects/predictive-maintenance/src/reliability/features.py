"""Feature engineering. AI4I: physics-motivated point features. C-MAPSS: trailing windows (cycles <= t)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import AI4IConfig, CMAPSSConfig
from .contracts import DataContractError, assert_no_label_leakage


def ai4i_features(df: pd.DataFrame, cfg: AI4IConfig) -> pd.DataFrame:
    """Derived features from cleaned AI4I rows. Never touches the label or failure-mode columns."""
    assert_no_label_leakage(cfg.features, cfg.forbidden_features, cfg.label)
    f = pd.DataFrame(index=df.index)
    f["air_temp_c"] = df["air_temp_c"].astype(float)
    f["process_temp_c"] = df["process_temp_c"].astype(float)
    f["temp_diff_c"] = f["process_temp_c"] - f["air_temp_c"]
    f["rpm"] = df["rpm"].astype(float)
    f["torque_nm"] = df["torque_nm"].astype(float)
    f["tool_wear_min"] = df["tool_wear_min"].astype(float)
    f["power_w"] = f["torque_nm"] * f["rpm"] * 2 * np.pi / 60.0
    f["wear_torque"] = f["tool_wear_min"] * f["torque_nm"]
    t = df["type"].astype(str)
    f["type_l"] = (t == "L").astype(float)
    f["type_m"] = (t == "M").astype(float)
    missing = [c for c in cfg.features if c not in f.columns]
    if missing:
        raise DataContractError(f"unknown AI4I features requested: {missing}")
    return f[list(cfg.features)]


def ai4i_time_split(df: pd.DataFrame, cfg: AI4IConfig) -> dict[str, np.ndarray]:
    """Time-ordered split by UDI: train | calibration | test blocks (no shuffling).

    UDI is the process order, so later blocks are 'future' relative to earlier ones. Each block must hold
    at least `min_positives_per_split` failures; this is the stratification check.
    """
    order = np.argsort(df["udi"].to_numpy(), kind="stable")
    n = len(order)
    a, b = int(n * cfg.train_frac), int(n * (cfg.train_frac + cfg.calib_frac))
    idx = {"train": order[:a], "calib": order[a:b], "test": order[b:]}
    y = df[cfg.label].to_numpy()
    for k, v in idx.items():
        if int(y[v].sum()) < cfg.min_positives_per_split:
            raise DataContractError(
                f"ai4i split '{k}' has {int(y[v].sum())} failures (< {cfg.min_positives_per_split})")
    return idx


def ai4i_stratified_split(y: np.ndarray, fracs: tuple[float, float], seed: int) -> dict[str, np.ndarray]:
    """Stratified random split (sensitivity analysis only; it ignores time order)."""
    rng = np.random.default_rng(seed)
    parts: dict[str, list] = {"train": [], "calib": [], "test": []}
    for cls in (0, 1):
        ids = rng.permutation(np.flatnonzero(y == cls))
        a, b = int(len(ids) * fracs[0]), int(len(ids) * (fracs[0] + fracs[1]))
        parts["train"].append(ids[:a])
        parts["calib"].append(ids[a:b])
        parts["test"].append(ids[b:])
    return {k: np.sort(np.concatenate(v)) for k, v in parts.items()}


def add_rul(train: pd.DataFrame, cap: int) -> pd.DataFrame:
    """Piecewise-linear RUL target: min(cap, last_cycle - cycle). Raw RUL kept for evaluation."""
    out = train.copy()
    last = out.groupby("unit")["cycle"].transform("max")
    out["rul_raw"] = (last - out["cycle"]).astype(int)
    out["rul"] = np.minimum(out["rul_raw"], cap).astype(float)
    return out


def _roll(g: pd.core.groupby.SeriesGroupBy, w: int, fn: str) -> pd.Series:
    r = g.rolling(w, min_periods=1)
    return getattr(r, fn)().reset_index(level=0, drop=True)


def cmapss_features(df: pd.DataFrame, sensors: list[str], cfg: CMAPSSConfig) -> pd.DataFrame:
    """Trailing-window features per engine using only cycles <= t (rolling windows look backwards).

    For each sensor: current value; for each window w: mean, std and least-squares slope vs cycle.
    """
    d = df.sort_values(["unit", "cycle"], kind="stable")
    feats = {"cycle": d["cycle"].astype(float)}
    cyc = d["cycle"].astype(float)
    g_c = cyc.groupby(d["unit"])
    for w in cfg.windows:
        mc = _roll(g_c, w, "mean")
        mcc = _roll((cyc * cyc).groupby(d["unit"]), w, "mean")
        var_c = (mcc - mc * mc).to_numpy()
        for s in sensors:
            x = d[s].astype(float)
            g = x.groupby(d["unit"])
            m = _roll(g, w, "mean")
            mxc = _roll((x * cyc).groupby(d["unit"]), w, "mean")
            cov = (mxc - m * mc).to_numpy()
            feats[f"{s}_mean{w}"] = m
            feats[f"{s}_std{w}"] = _roll(g, w, "std").fillna(0.0)
            feats[f"{s}_slope{w}"] = pd.Series(np.where(var_c > 1e-9, cov / np.maximum(var_c, 1e-9), 0.0),
                                               index=d.index)
    for s in sensors:
        feats[s] = d[s].astype(float)
    out = pd.DataFrame(feats, index=d.index)
    out.insert(0, "unit", d["unit"].to_numpy())
    return out.loc[df.index] if df.index.equals(d.index) else out


def last_cycle_rows(feats: pd.DataFrame) -> pd.DataFrame:
    """The final available row per engine (the official test evaluation point)."""
    idx = feats.groupby("unit")["cycle"].idxmax()
    return feats.loc[idx].sort_values("unit")


def unit_split(units: np.ndarray, val_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Engine-grouped split: every engine is entirely in train or entirely in validation."""
    u = np.unique(units)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(u)
    n_val = max(1, int(round(len(u) * val_frac)))
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])
