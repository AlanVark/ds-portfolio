"""Synthetic station-week panel with a KNOWN treatment effect.

Design choices that make naive analysis fail on purpose:
* Larger stations adopt earlier (selection on size) and have lower baseline cost.
* A common downward cost trend and a year-end peak make pre/post comparisons biased.
* Effects grow with exposure and differ by station size, so two-way fixed effects
  with staggered adoption uses already-treated stations as controls and is biased.

Nothing here represents any real company's data or outcomes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SimulationConfig


def simulate_panel(cfg: SimulationConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    n, t_max = cfg.n_stations, cfg.n_weeks
    weeks = np.arange(1, t_max + 1)

    size = rng.lognormal(mean=np.log(8000), sigma=0.35, size=n)
    large = size > np.median(size)
    region = rng.integers(0, 4, n)

    # Staggered adoption with selection on (noisy) size.
    order = np.argsort(-(size * rng.lognormal(0.0, 0.3, n)))
    g = np.full(n, np.nan)
    pos = 0
    for start, share in zip(cfg.cohorts, cfg.cohort_share, strict=True):
        k = int(round(share * n))
        g[order[pos : pos + k]] = start
        pos += k

    alpha = 1.10 - 0.08 * np.log(size / 8000) + rng.normal(0, 0.05, n)
    season = 0.06 * np.sin(2 * np.pi * weeks / 52) + 0.12 * ((weeks % 52) >= 47)
    trend = -0.0015 * (weeks - 1)
    region_shock = rng.normal(0, 0.02, (4, t_max))

    with np.errstate(invalid="ignore"):
        e = weeks[None, :] - g[:, None]  # NaN for never treated
    treated_now = np.nan_to_num(e, nan=-1) >= 0
    exposure = np.where(treated_now, np.minimum(np.nan_to_num(e, nan=0), cfg.dynamic_cap), 0)
    mult = np.where(large, cfg.large_station_multiplier, 1.0)[:, None]
    tau = np.where(treated_now, (cfg.base_effect + cfg.dynamic_slope * exposure) * mult, 0.0)
    if cfg.scenario == "null":
        tau = np.zeros_like(tau)

    drift = np.zeros((n, t_max))
    if cfg.scenario == "violated_trend":
        ever = ~np.isnan(g)
        drift = cfg.trend_violation * (weeks - 1)[None, :] * ever[:, None]

    y = (
        alpha[:, None]
        + season[None, :]
        + trend[None, :]
        + region_shock[region]
        + drift
        + tau
        + rng.normal(0, cfg.noise_sd, (n, t_max))
    )
    units = rng.poisson(size[:, None] * (1 + 0.3 * season[None, :]))
    hours = units * 0.012 * (y / 1.1) * rng.lognormal(0, 0.03, (n, t_max))

    df = pd.DataFrame(
        {
            "station_id": np.repeat([f"ST{i:04d}" for i in range(n)], t_max),
            "week": np.tile(weeks, n),
            "treatment_start": np.repeat(g, t_max),
            "region": np.repeat(region, t_max),
            "size_band": np.repeat(np.where(large, "large", "small"), t_max),
            "eligible_units": units.ravel(),
            "labor_hours": hours.ravel().round(2),
            "cost_per_unit": y.ravel(),
            "true_effect": tau.ravel(),
        }
    )
    df["cost"] = (df["cost_per_unit"] * df["eligible_units"]).round(2)
    df["throughput"] = (df["eligible_units"] / df["labor_hours"]).round(3)
    if cfg.missing_rate > 0:
        keep = rng.random(len(df)) >= cfg.missing_rate
        df = df.loc[keep].reset_index(drop=True)
    if cfg.dirty_records > 0:
        df = inject_dirty_records(df, cfg.dirty_records, seed=cfg.seed + 1)
    return df


DIRTY_RULES = ("duplicate_station_week", "out_of_range_week", "missing_outcome",
               "nonpositive_eligible_units", "impossible_labor_hours")


def inject_dirty_records(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Add ``n`` bad records per cleaning rule, using distinct source rows so counts are exact.

    * duplicate_station_week: an exact key copy with a different outcome (keep-first must win)
    * out_of_range_week: a copy dated week 0 or 9999
    * missing_outcome: outcome set to NaN
    * nonpositive_eligible_units: eligible units set to 0 or a negative count
    * impossible_labor_hours: labour hours multiplied by 60 or made negative
    The ``dirty_rule`` column records the injected rule (empty for clean rows); cleaning never reads it.
    """
    rng = np.random.default_rng(seed)
    if 5 * n > len(df):
        raise ValueError("too many dirty records requested for this panel")
    out = df.copy()
    out["dirty_rule"] = ""
    idx = rng.choice(len(out), size=5 * n, replace=False)
    dup_src, week_src, miss, units, hours = (idx[i * n:(i + 1) * n] for i in range(5))

    out.loc[miss, "cost_per_unit"] = np.nan
    out.loc[miss, "dirty_rule"] = "missing_outcome"
    signs = np.where(np.arange(n) % 2 == 0, 0, -1)
    out.loc[units, "eligible_units"] = signs * out.loc[units, "eligible_units"].to_numpy()
    out.loc[units, "dirty_rule"] = "nonpositive_eligible_units"
    factor = np.where(np.arange(n) % 2 == 0, 60.0, -1.0)
    out.loc[hours, "labor_hours"] = out.loc[hours, "labor_hours"].to_numpy() * factor
    out.loc[hours, "dirty_rule"] = "impossible_labor_hours"

    dups = out.loc[dup_src].copy()
    dups["cost_per_unit"] = dups["cost_per_unit"] + 0.5
    dups["dirty_rule"] = "duplicate_station_week"
    bad_weeks = out.loc[week_src].copy()
    bad_weeks["week"] = np.where(np.arange(n) % 2 == 0, 0, 9999)
    bad_weeks["dirty_rule"] = "out_of_range_week"
    return pd.concat([out, dups, bad_weeks], ignore_index=True)
