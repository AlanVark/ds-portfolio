"""Identification diagnostics: balance, pre-trends, placebo and trend sensitivity."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .contracts import pre_period_baseline
from .estimators import cohort_time_att, to_panel


def covariate_balance(df: pd.DataFrame, cfg: Config) -> list[dict]:
    """Standardised mean differences of pre-period covariates, each cohort vs never-treated."""
    data = cfg.data
    if not data.covariates:
        return []
    base = pre_period_baseline(df, data)
    g = df.groupby(data.unit)[data.treatment].first().reindex(base.index)
    ref = base[g.isna()]
    rows = []
    for cohort in sorted(g.dropna().unique()):
        grp = base[g == cohort]
        for cov in data.covariates:
            pooled = np.sqrt((grp[cov].var() + ref[cov].var()) / 2)
            smd = float((grp[cov].mean() - ref[cov].mean()) / pooled) if pooled > 0 else 0.0
            rows.append({"cohort": int(cohort), "covariate": cov, "smd": smd})
    return rows


def pretrend_test(result: dict) -> dict:
    """Joint bootstrap Wald test that all pre-period event-study coefficients are zero."""
    draws = {k: v for k, v in result["event_draws"].items() if k <= -2}
    if len(draws) < 2:
        return {"stat": None, "p_value": None, "n_coefficients": len(draws)}
    mat = np.column_stack([draws[k] for k in sorted(draws)])
    point, boot = mat[0], mat[1:]
    boot = boot[np.all(np.isfinite(boot), axis=1)]
    prec = np.linalg.pinv(np.cov(boot, rowvar=False))
    stat = float(point @ prec @ point)
    centred = boot - point
    boot_stats = np.einsum("bi,ij,bj->b", centred, prec, centred)
    p = float((1 + np.sum(boot_stats >= stat)) / (boot_stats.size + 1))
    return {"stat": stat, "p_value": p, "n_coefficients": int(mat.shape[1])}


def placebo_test(df: pd.DataFrame, cfg: Config, n_boot: int = 199) -> dict:
    """Shift each cohort's adoption back by placebo_shift weeks using pre-period data only."""
    data, est = cfg.data, cfg.estimation
    pre = df[df[data.treatment].isna() | (df[data.time] < df[data.treatment])].copy()
    pre[data.treatment] = pre[data.treatment] - est.placebo_shift
    last_pre = df[data.treatment].max() - 1
    pre = pre[pre[data.time] <= last_pre]
    ok = pre[data.treatment].isna() | (pre[data.treatment] > pre[data.time].min())
    pre = pre[ok]
    panel = to_panel(pre, data.unit, data.time, data.treatment, data.outcome, truth_col=None)
    res = cohort_time_att(panel, est.control_group, n_boot, est.seed + 1,
                          est.min_controls_per_cell, est.alpha, est.event_window)
    o = res["overall"]
    o["covers_zero"] = bool(o["ci_low"] <= 0 <= o["ci_high"])
    return o


def trend_sensitivity(result: dict) -> dict:
    """Linear differential-trend sensitivity (in the spirit of Rambachan & Roth).

    Fits a line through pre-period coefficients (anchored at e=-1 -> 0), removes the
    extrapolated trend from post-period coefficients and reports the trend slope that
    would be needed to erase the average post-period effect (breakdown slope).
    """
    es = [r for r in result["event_study"]]
    pre = [(r["e"], r["estimate"]) for r in es if r["e"] <= -1]
    post = [(r["e"], r["estimate"]) for r in es if r["e"] >= 0]
    if len(pre) < 3 or not post:
        return {"slope": None}
    x = np.array([p[0] + 1 for p in pre], float)
    y = np.array([p[1] for p in pre], float)
    slope = float((x @ y) / (x @ x))  # regression through the origin at e=-1
    pe = np.array([p[0] for p in post], float)
    pv = np.array([p[1] for p in post], float)
    adjusted = pv - slope * (pe + 1)
    avg_post = float(pv.mean())
    breakdown = float(avg_post / (pe + 1).mean())
    return {"pre_trend_slope": slope, "avg_post_effect": avg_post,
            "trend_adjusted_avg_post_effect": float(adjusted.mean()),
            "breakdown_slope": breakdown,
            "breakdown_ratio": float(abs(breakdown) / max(abs(slope), 1e-12))}
