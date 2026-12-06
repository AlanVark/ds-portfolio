"""Capacity decision: newsvendor quantile -> labour hours -> headcount, and a SIMULATED operating-cost
comparison of staffing policies on the backtest (illustrative costs from config, not realised savings)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CapacityConfig
from .hierarchy import Panel
from .probabilistic import qcol


def critical_ratio(cost_under: float, cost_over: float) -> float:
    """Newsvendor optimum: staff to the cu / (cu + co) quantile of demand."""
    if cost_under <= 0 or cost_over <= 0:
        raise ValueError("costs must be positive")
    return cost_under / (cost_under + cost_over)


def labour_hours(units, units_per_hour: float) -> np.ndarray:
    return np.asarray(units, float) / units_per_hour


def headcount(hours, shift_hours: float) -> np.ndarray:
    """Whole people needed to cover the hours (rounded up)."""
    return np.ceil(np.asarray(hours, float) / shift_hours - 1e-9).astype(int)


def operating_cost(demand_units, staffed_hours, cap: CapacityConfig) -> np.ndarray:
    """Per store-day cost: cu x hours short + co x idle hours."""
    need = labour_hours(demand_units, cap.units_per_hour)
    staffed = np.asarray(staffed_hours, float)
    return cap.cost_under_per_hour * np.maximum(need - staffed, 0) + cap.cost_over_per_hour * np.maximum(
        staffed - need, 0)


def cost_curve(df: pd.DataFrame, taus: list[float], cap: CapacityConfig) -> pd.DataFrame:
    """Mean simulated cost per store-day when staffing to each quantile level."""
    y = df["y"].to_numpy()
    rows = []
    for t in taus:
        hrs = labour_hours(df[qcol(t)].to_numpy(), cap.units_per_hour)
        c = operating_cost(y, hrs, cap)
        need = labour_hours(y, cap.units_per_hour)
        rows.append({"tau": t, "mean_cost": float(c.mean()), "short_day_share": float(np.mean(hrs < need)),
                     "mean_hours": float(hrs.mean())})
    return pd.DataFrame(rows)


def compare_policies(policies: dict[str, np.ndarray], demand: np.ndarray, blocks: np.ndarray,
                     reference: str, cap: CapacityConfig) -> dict:
    """Mean simulated cost per store-day for each policy, and paired block-bootstrap 95% CIs for the cost
    difference of every policy versus ``reference`` (blocks = origin x store, resampled with replacement)."""
    rng = np.random.default_rng(cap.seed)
    ub, inv = np.unique(blocks, return_inverse=True)
    nb = ub.size
    costs = {k: operating_cost(demand, v, cap) for k, v in policies.items()}
    cnt = np.bincount(inv, minlength=nb).astype(float)
    draws = rng.integers(0, nb, size=(cap.n_boot, nb))
    w = np.zeros((cap.n_boot, nb))
    np.add.at(w, (np.repeat(np.arange(cap.n_boot), nb), draws.ravel()), 1.0)
    out = {"policies": {}, "reference": reference, "n_store_days": int(len(demand)), "n_blocks": int(nb)}
    ref_sum = np.bincount(inv, weights=costs[reference], minlength=nb)
    for k, c in costs.items():
        s = np.bincount(inv, weights=c, minlength=nb)
        entry = {"mean_cost": float(c.mean()), "total_cost": float(c.sum())}
        if k != reference:
            diff = (w @ (s - ref_sum)) / (w @ cnt)
            entry["diff_vs_reference"] = float(c.mean() - costs[reference].mean())
            entry["diff_ci95"] = [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))]
        out["policies"][k] = entry
    return out


def capacity_plan(fc: pd.DataFrame, tau: float, cap: CapacityConfig) -> pd.DataFrame:
    """Staffing recommendation per store-day from the tau quantile of the demand forecast."""
    q = fc[qcol(tau)].to_numpy()
    hrs = labour_hours(q, cap.units_per_hour)
    out = fc[["node", "forecast_origin", "target_date", "horizon", "model_version"]].copy()
    out["quantile"] = tau
    out["demand_units_q"] = np.round(q, 1)
    out["labour_hours"] = np.round(hrs, 1)
    out["headcount"] = headcount(hrs, cap.shift_hours)
    out["p50_units"] = np.round(fc[qcol(0.5)].to_numpy(), 1)
    p50_hours = labour_hours(fc[qcol(0.5)].to_numpy(), cap.units_per_hour)
    out["p50_headcount"] = headcount(p50_hours, cap.shift_hours)
    return out


def warehouse_day(panel: Panel, cap: CapacityConfig) -> pd.DataFrame:
    """Store-day ('warehouse-day') aggregate: units and labour hours needed at the configured rate."""
    idx = panel.level_idx("store")
    n = panel.n_obs
    units = panel.y[idx, :n]
    return pd.DataFrame({
        "node": np.repeat([panel.nodes[i] for i in idx], n),
        "date": np.tile(panel.dates[:n].strftime("%Y-%m-%d"), idx.size),
        "units": units.ravel(),
        "labour_hours_needed": np.round(units.ravel() / cap.units_per_hour, 2),
        "promo_share": np.round(panel.exog["promo_share"][idx, :n].ravel(), 4),
        "active_items": panel.exog["n_active"][idx, :n].ravel().astype(int)})
