"""Monte Carlo check of bias, RMSE and CI coverage against simulated truth.

Every replicate draws a fresh panel (seed = simulation.seed + 1000 + r), so results are reproducible
and replicates can be run in chunks (``rep_offset``) and pooled with ``summarise_monte_carlo``.
"""
from __future__ import annotations

import numpy as np

from .config import Config
from .crosssection import cross_sectional_estimates
from .estimators import cohort_time_att, to_panel, twfe
from .simulate import simulate_panel


def monte_carlo_draws(cfg: Config, reps: int = 100, n_boot: int = 199, rep_offset: int = 0,
                      cross_section: bool = True) -> list[dict]:
    """One dict per replicate with each estimator's estimate and the truth of its estimand."""
    d, e = cfg.data, cfg.estimation
    rows = []
    for r in range(rep_offset, rep_offset + reps):
        sim = cfg.simulation.model_copy(update={"seed": cfg.simulation.seed + 1000 + r})
        df = simulate_panel(sim)
        panel = to_panel(df, d.unit, d.time, d.treatment, d.outcome)
        o = cohort_time_att(panel, e.control_group, n_boot, e.seed + r,
                            e.min_controls_per_cell, e.alpha, e.event_window)["overall"]
        row = {"rep": r, "did": o["estimate"], "did_truth": o["true_value"],
               "did_covered": bool(o["ci_low"] <= o["true_value"] <= o["ci_high"]),
               "twfe": twfe(df, d.unit, d.time, d.treatment, d.outcome)["estimate"]}
        if cross_section:
            cs = cross_sectional_estimates(df, cfg, bootstrap=False)
            reg = cs["regression"]
            row.update(cs_truth=cs["true_value"], cs_truth_trimmed=cs["true_value_trimmed"],
                       naive_cs=cs["naive_difference"]["estimate"], regression=reg["estimate"],
                       regression_covered=bool(reg["ci_low"] <= cs["true_value"] <= reg["ci_high"]),
                       ipw=cs["ipw"]["estimate"], aipw=cs["aipw"]["estimate"])
        rows.append(row)
    return rows


def _mc_stats(est: np.ndarray, truth: np.ndarray) -> tuple[float, float, float]:
    err = est - truth
    return float(err.mean()), float(err.std(ddof=1) / np.sqrt(err.size)), float(np.sqrt((err ** 2).mean()))


def summarise_monte_carlo(rows: list[dict], alpha: float = 0.05) -> dict:
    """Bias (with Monte Carlo SE), RMSE and coverage (with binomial SE) for each estimator."""
    reps = len(rows)

    def col(k: str) -> np.ndarray:
        return np.array([r[k] for r in rows], float)

    out = {"reps": reps, "nominal": 1 - alpha}
    b, se, rmse = _mc_stats(col("did"), col("did_truth"))
    out.update(cohort_time_bias=b, cohort_time_bias_mc_se=se, cohort_time_rmse=rmse)
    b, se, rmse = _mc_stats(col("twfe"), col("did_truth"))
    out.update(twfe_bias=b, twfe_bias_mc_se=se, twfe_rmse=rmse)
    cov = float(col("did_covered").mean())
    out.update(ci_coverage=cov, ci_coverage_mc_se=float(np.sqrt(cov * (1 - cov) / reps)))
    if rows and "aipw" in rows[0]:
        for name, truth in (("naive_cs", "cs_truth"), ("regression", "cs_truth"),
                            ("ipw", "cs_truth_trimmed"), ("aipw", "cs_truth_trimmed")):
            b, se, rmse = _mc_stats(col(name), col(truth))
            out.update({f"{name}_bias": b, f"{name}_bias_mc_se": se, f"{name}_rmse": rmse})
        rc = float(col("regression_covered").mean())
        out.update(regression_cr1_coverage=rc,
                   regression_cr1_coverage_mc_se=float(np.sqrt(rc * (1 - rc) / reps)))
    return out


def monte_carlo(cfg: Config, reps: int = 100, n_boot: int = 199, cross_section: bool = True) -> dict:
    """Run ``reps`` replicates and summarise them."""
    rows = monte_carlo_draws(cfg, reps, n_boot, cross_section=cross_section)
    return summarise_monte_carlo(rows, cfg.estimation.alpha)
