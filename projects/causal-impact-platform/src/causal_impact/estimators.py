"""Estimators: naive pre/post, TWFE, and cohort-time DiD (Callaway & Sant'Anna style).

The cohort-time estimator computes ATT(g, t) for every adoption cohort g and week t
against never-treated or not-yet-treated controls using a universal base week g-1,
then aggregates to an overall ATT and an event study. Uncertainty comes from a
station-level (cluster) bootstrap, stratified by cohort, evaluated in one vectorised pass.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Panel:
    units: np.ndarray
    weeks: np.ndarray
    y: np.ndarray            # (N, T) with NaN for missing
    g: np.ndarray            # (N,) adoption week, +inf if never treated
    tau: np.ndarray | None   # (N, T) simulated truth if present


def to_panel(df: pd.DataFrame, unit: str, time: str, treat: str, outcome: str,
             truth_col: str | None = "true_effect") -> Panel:
    weeks = np.arange(int(df[time].min()), int(df[time].max()) + 1)
    wide = df.pivot(index=unit, columns=time, values=outcome).reindex(columns=weeks)
    g = df.groupby(unit)[treat].first().reindex(wide.index).fillna(np.inf).to_numpy(float)
    tau = None
    if truth_col and truth_col in df.columns:
        tau = df.pivot(index=unit, columns=time, values=truth_col).reindex(
            index=wide.index, columns=weeks).to_numpy(float)
    return Panel(wide.index.to_numpy(), weeks, wide.to_numpy(float), g, tau)


def bootstrap_weights(g: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Row 0 = point estimate (all ones). Rows 1..B = cluster resamples within cohort strata."""
    rng = np.random.default_rng(seed)
    w = np.ones((n_boot + 1, g.size))
    for stratum in np.unique(g):
        idx = np.flatnonzero(g == stratum)
        w[1:, idx] = rng.multinomial(idx.size, np.full(idx.size, 1.0 / idx.size), size=n_boot)
    return w


def cohort_time_att(panel: Panel, control_group: str = "never_treated", n_boot: int = 499,
                    seed: int = 2026, min_controls: int = 1, alpha: float = 0.05,
                    event_window: tuple[int, int] = (-12, 16)) -> dict:
    w = bootstrap_weights(panel.g, n_boot, seed)
    col = {int(wk): i for i, wk in enumerate(panel.weeks)}
    cohorts = sorted(int(c) for c in np.unique(panel.g[np.isfinite(panel.g)]))
    cells, dropped = [], []
    att_draws, n_draws, truth = [], [], []

    for g in cohorts:
        base = g - 1
        if base not in col:
            dropped.append({"g": g, "t": None, "reason": "no pre-period"})
            continue
        yb = panel.y[:, col[base]]
        for t in panel.weeks:
            t = int(t)
            if t == base:
                continue
            diff = panel.y[:, col[t]] - yb
            ok = np.isfinite(diff)
            treated = (panel.g == g) & ok
            if control_group == "never_treated":
                control = np.isinf(panel.g) & ok
            else:
                control = (panel.g > max(t, base)) & (panel.g != g) & ok
            nt, nc = int(treated.sum()), int(control.sum())
            if nt == 0:
                continue
            if nc < min_controls:
                dropped.append({"g": g, "t": t, "reason": f"{nc} controls < {min_controls}"})
                continue
            d = np.nan_to_num(diff)
            wt, wc = w[:, treated], w[:, control]
            st, sc = wt.sum(1), wc.sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                att = wt @ d[treated] / st - wc @ d[control] / sc
            att_draws.append(att)
            n_draws.append(st)
            cells.append({"g": g, "t": t, "e": t - g, "n_treated": nt, "n_control": nc})
            if panel.tau is not None:
                truth.append(float(np.nanmean(panel.tau[treated, col[t]])))

    if not cells:
        raise ValueError("no estimable (cohort, week) cells; check overlap and control group")

    att_draws = np.vstack(att_draws).T      # (B+1, cells)
    n_draws = np.vstack(n_draws).T
    e = np.array([c["e"] for c in cells])

    def aggregate(mask: np.ndarray) -> np.ndarray:
        a, n = att_draws[:, mask], n_draws[:, mask]
        good = np.isfinite(a)
        return np.where(good, a * n, 0).sum(1) / np.where(good, n, 0).sum(1)

    def summarise(draws: np.ndarray) -> dict:
        boot = draws[1:][np.isfinite(draws[1:])]
        lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
        return {"estimate": float(draws[0]), "se": float(boot.std(ddof=1)),
                "ci_low": float(lo), "ci_high": float(hi)}

    post = e >= 0
    overall_draws = aggregate(post)
    overall = summarise(overall_draws)
    if truth:
        tr = np.array(truth)
        overall["true_value"] = float(np.average(tr[post], weights=n_draws[0, post]))

    gs = np.array([c["g"] for c in cells])
    by_cohort = []
    for cohort in cohorts:
        m = post & (gs == cohort)
        if not m.any():
            continue
        row = {"cohort": int(cohort), **summarise(aggregate(m)), "n_cells": int(m.sum())}
        if truth:
            row["true_value"] = float(np.average(np.array(truth)[m], weights=n_draws[0, m]))
        by_cohort.append(row)

    lo, hi = event_window
    es_rows, es_draws = [], {}
    for k in range(lo, hi + 1):
        m = e == k
        if k == -1:
            ref = {"e": -1, "estimate": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0,
                   "n_cells": 0, "reference": True}
            if truth:
                ref["true_value"] = 0.0
            es_rows.append(ref)
            continue
        if not m.any():
            continue
        dr = aggregate(m)
        es_draws[k] = dr
        row = {"e": k, **summarise(dr), "n_cells": int(m.sum()), "reference": False}
        if truth:
            row["true_value"] = float(np.average(np.array(truth)[m], weights=n_draws[0, m]))
        es_rows.append(row)

    att_gt = pd.DataFrame(cells)
    att_gt["att"] = att_draws[0]
    if truth:
        att_gt["true_att"] = truth

    return {"overall": overall, "event_study": es_rows, "event_draws": es_draws,
            "att_gt": att_gt, "dropped_cells": dropped, "n_boot": n_boot,
            "control_group": control_group, "overall_draws": overall_draws, "by_cohort": by_cohort}


def naive_pre_post(df: pd.DataFrame, unit: str, time: str, treat: str, outcome: str) -> float:
    tr = df[df[treat].notna()].dropna(subset=[outcome])
    post = tr[time] >= tr[treat]
    means = tr.groupby([tr[unit], post])[outcome].mean().unstack()
    return float((means[True] - means[False]).mean())


def _demean_two_way(x: pd.Series, a: pd.Series, b: pd.Series, tol: float = 1e-10,
                    max_iter: int = 1000) -> pd.Series:
    x = x.astype(float).copy()
    for _ in range(max_iter):
        x_new = x - x.groupby(a).transform("mean")
        x_new = x_new - x_new.groupby(b).transform("mean")
        if np.max(np.abs(x_new - x)) < tol:
            return x_new
        x = x_new
    return x


def twfe(df: pd.DataFrame, unit: str, time: str, treat: str, outcome: str) -> dict:
    """Static two-way fixed effects DiD with station-clustered (CR1) standard errors."""
    d = df[[unit, time, treat, outcome]].dropna(subset=[outcome]).reset_index(drop=True)
    treated = (d[time] >= d[treat]).astype(float)
    y_t = _demean_two_way(d[outcome], d[unit], d[time])
    d_t = _demean_two_way(treated, d[unit], d[time])
    sxx = float((d_t * d_t).sum())
    beta = float((d_t * y_t).sum() / sxx)
    resid = y_t - beta * d_t
    score = (d_t * resid).groupby(d[unit]).sum()
    n_clusters = score.size
    se = float(np.sqrt(n_clusters / (n_clusters - 1) * (score ** 2).sum()) / sxx)
    return {"estimate": beta, "se": se, "ci_low": beta - 1.96 * se, "ci_high": beta + 1.96 * se}
