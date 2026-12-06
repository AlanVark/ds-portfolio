"""Sensitivity of the cross-sectional estimate to unmeasured confounding.

E-value (VanderWeele & Ding, 2017): the minimum strength of association, on the risk-ratio scale, that an
unmeasured confounder would need with both treatment and outcome to explain away the estimate:

    E = RR + sqrt(RR * (RR - 1)),   with RR inverted first if RR < 1.

For a continuous outcome the standardised difference d = estimate / SD(Y | control) is converted with
the approximation RR ~= exp(0.91 * d) (VanderWeele, 2017). The E-value of the confidence interval uses the
limit closest to the null and is 1 when the interval covers zero.

Omitted binary confounder (simple bias formula): an unobserved U with outcome effect gamma (outcome units)
and prevalence gap delta = P(U=1 | D=1) - P(U=1 | D=0) biases the estimate by gamma * delta. The grid shows
the estimate after removing the worst-case bias (towards zero). It is benchmarked against the shift that
ALL observed covariates produced (|naive - adjusted|).
"""
from __future__ import annotations

import numpy as np


def evalue_rr(rr: float) -> float:
    """E-value for a risk ratio."""
    rr = float(rr)
    if rr <= 0 or not np.isfinite(rr):
        raise ValueError("risk ratio must be positive and finite")
    if rr < 1:
        rr = 1.0 / rr
    return float(rr + np.sqrt(rr * (rr - 1.0)))


def evalue_continuous(estimate: float, ci_low: float, ci_high: float, sd: float) -> dict:
    """E-values for a mean difference on a continuous outcome via RR ~= exp(0.91 d)."""
    if sd <= 0:
        raise ValueError("sd must be positive")
    d = estimate / sd
    e_point = evalue_rr(np.exp(0.91 * abs(d)))
    if ci_low <= 0 <= ci_high:
        e_ci = 1.0
    else:
        near = min(abs(ci_low), abs(ci_high))
        e_ci = evalue_rr(np.exp(0.91 * near / sd))
    return {"standardised_difference": float(d), "rr_approx": float(np.exp(0.91 * abs(d))),
            "evalue_point": e_point, "evalue_ci": float(e_ci)}


def omitted_confounder_grid(estimate: float, effects: list[float], imbalances: list[float],
                            observed_shift: float | None = None) -> dict:
    """Worst-case bias gamma*delta pulled towards zero for each (gamma, delta) pair."""
    sign = 1.0 if estimate >= 0 else -1.0
    rows = []
    for gamma in effects:
        for delta in imbalances:
            bias = gamma * delta
            adjusted = estimate - sign * bias
            rows.append({"gamma": float(gamma), "delta": float(delta), "bias": float(bias),
                         "adjusted": float(adjusted), "explained_away": bool(sign * adjusted <= 0)})
    out = {"rows": rows, "breakdown_gamma_times_delta": float(abs(estimate))}
    if observed_shift is not None and observed_shift > 0:
        out["observed_covariate_shift"] = float(observed_shift)
        out["breakdown_vs_observed"] = float(abs(estimate) / observed_shift)
    return out
