"""Retention experiment design: analytic sample size / power for a randomized holdout of the offer,
sample-ratio-mismatch check and guardrail definitions. Pure math; no scipy needed."""
from __future__ import annotations

import math

_A = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02,
      -3.066479806614716e01, 2.506628277459239e00]
_B = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01,
      -1.328068155288572e01]
_C = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00,
      4.374664141464968e00, 2.938163982698783e00]
_D = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]


def norm_cdf(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    """Standard normal quantile (Acklam's rational approximation + one Newton step, |error| < 1e-12)."""
    if not 0 < p < 1:
        raise ValueError("p must be in (0, 1)")
    lo = 0.02425
    if p < lo:
        q = math.sqrt(-2 * math.log(p))
        x = (((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / \
            ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1)
    elif p > 1 - lo:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / \
            ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1)
    else:
        q = p - 0.5
        r = q * q
        x = (((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r + _A[5]) * q / \
            (((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r + _B[4]) * r + 1)
    e = norm_cdf(x) - p
    return x - e * math.sqrt(2 * math.pi) * math.exp(x * x / 2)


def sample_size_two_proportions(p_control: float, p_treat: float, alpha: float = 0.05, power: float = 0.8,
                                treat_share: float = 0.5) -> dict:
    """Total n for a two-sided two-proportion z-test with allocation `treat_share` to treatment
    (pooled variance under H0, unpooled under H1)."""
    if not (0 < p_control < 1 and 0 < p_treat < 1) or p_control == p_treat:
        raise ValueError("need two different proportions in (0, 1)")
    k = treat_share / (1 - treat_share)  # n_t = k * n_c
    za, zb = norm_ppf(1 - alpha / 2), norm_ppf(power)
    pbar = (p_treat * k + p_control) / (1 + k)
    num = (za * math.sqrt(pbar * (1 - pbar) * (1 + 1 / k))
           + zb * math.sqrt(p_control * (1 - p_control) + p_treat * (1 - p_treat) / k)) ** 2
    n_c = math.ceil(num / (p_treat - p_control) ** 2)
    n_t = math.ceil(k * n_c)
    return {"n_control": n_c, "n_treatment": n_t, "n_total": n_c + n_t, "p_control": p_control,
            "p_treatment": p_treat, "alpha": alpha, "power": power, "treat_share": treat_share}


def power_two_proportions(p_control: float, p_treat: float, n_control: int, n_treat: int,
                          alpha: float = 0.05) -> float:
    """Power of the two-sided z-test for given arm sizes."""
    za = norm_ppf(1 - alpha / 2)
    pbar = (p_control * n_control + p_treat * n_treat) / (n_control + n_treat)
    se0 = math.sqrt(pbar * (1 - pbar) * (1 / n_control + 1 / n_treat))
    se1 = math.sqrt(p_control * (1 - p_control) / n_control + p_treat * (1 - p_treat) / n_treat)
    d = abs(p_treat - p_control)
    return float(norm_cdf((d - za * se0) / se1) + norm_cdf((-d - za * se0) / se1))


def srm_test(n_treat: int, n_control: int, expected_treat_share: float) -> dict:
    """Sample-ratio-mismatch chi-square test (1 df): p = erfc(sqrt(chi2 / 2))."""
    n = n_treat + n_control
    et, ec = n * expected_treat_share, n * (1 - expected_treat_share)
    chi2 = (n_treat - et) ** 2 / et + (n_control - ec) ** 2 / ec
    return {"chi2": chi2, "p_value": math.erfc(math.sqrt(chi2 / 2)), "observed_share": n_treat / max(n, 1)}


GUARDRAILS = [
    {"metric": "sample ratio (treatment share)",
     "rule": "SRM chi-square p >= srm_p_min, else stop and debug"},
    {"metric": "offer cost per incremental retained customer", "rule": "<= 30% of 12-month margin value"},
    {"metric": "margin per order in treatment", "rule": "not more than 5% below control (discount erosion)"},
    {"metric": "unsubscribe / complaint rate", "rule": "not more than 0.5 pp above control"},
    {"metric": "orders from customers NOT at risk (spillover / cannibalisation)",
     "rule": "monitored, no target"},
    {"metric": "selection rate by country group", "rule": "reviewed by a person before each wave"},
]


def minimum_detectable_relative_reduction(p_control: float, n_control: int, n_treat: int, alpha: float = 0.05,
                                          power: float = 0.8) -> float:
    """Smallest relative reduction of p_control detectable with the given arm sizes (bisection on power)."""
    lo, hi = 1e-6, 0.999
    if power_two_proportions(p_control, p_control * (1 - hi), n_control, n_treat, alpha) < power:
        return float("nan")
    for _ in range(80):
        mid = (lo + hi) / 2
        if power_two_proportions(p_control, p_control * (1 - mid), n_control, n_treat, alpha) >= power:
            hi = mid
        else:
            lo = mid
    return hi


def design_experiment(p_churn_targeted: float, relative_mde: float, alpha: float, power: float,
                      holdout_share: float, n_available: int) -> dict:
    """Size a holdout test of the retention offer among the customers the policy would target.

    The treatment arm gets the offer; the holdout arm (share `holdout_share`) does not. The MDE is a relative
    reduction of the churn rate among targeted customers."""
    p_c = p_churn_targeted
    p_t = p_c * (1 - relative_mde)
    need = sample_size_two_proportions(p_c, p_t, alpha, power, treat_share=1 - holdout_share)
    n_c = max(1, int(round(holdout_share * n_available)))
    n_t = max(1, n_available - n_c)
    achieved = power_two_proportions(p_c, p_t, n_c, n_t, alpha)
    waves = math.ceil(need["n_total"] / max(n_available, 1))
    mde_one = minimum_detectable_relative_reduction(p_c, n_c, n_t, alpha, power)
    return {"design": need, "per_wave_available": n_available, "power_one_wave": achieved,
            "waves_needed": waves, "relative_mde": relative_mde, "mde_one_wave": mde_one,
            "guardrails": GUARDRAILS}
