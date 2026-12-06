"""Design-stage tools: power, sample size, MDE, cluster design effect, CUPED, SRM and multiplicity."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .distributions import chi2_sf, norm_cdf, norm_ppf
from .results import StatResult
from .stattests import welch_t


def _z(alpha: float, two_sided: bool = True) -> float:
    return norm_ppf(1 - alpha / 2) if two_sided else norm_ppf(1 - alpha)


# ----------------------------------------------------------------------------------------- means
def power_two_means(n_per_arm: float, mde: float, sd: float, alpha: float = 0.05, ratio: float = 1.0,
                    two_sided: bool = True) -> float:
    """Analytic (normal-approximation) power of a two-sample comparison of means.

    ``ratio`` = n_treatment / n_control with ``n_per_arm`` the control size.
    """
    se = sd * math.sqrt(1 / n_per_arm + 1 / (n_per_arm * ratio))
    za = _z(alpha, two_sided)
    delta = abs(mde) / se
    pw = norm_cdf(delta - za)
    return pw + norm_cdf(-delta - za) if two_sided else pw


def sample_size_two_means(mde: float, sd: float, alpha: float = 0.05, power: float = 0.8,
                          ratio: float = 1.0, two_sided: bool = True) -> int:
    """Control-arm n for a mean difference: n = (z_a + z_b)^2 sd^2 (1 + 1/ratio) / mde^2."""
    za, zb = _z(alpha, two_sided), norm_ppf(power)
    return int(math.ceil((za + zb) ** 2 * sd ** 2 * (1 + 1 / ratio) / mde ** 2))


def mde_two_means(n_per_arm: float, sd: float, alpha: float = 0.05, power: float = 0.8,
                  ratio: float = 1.0) -> float:
    """Minimum detectable (absolute) mean difference at the given n, alpha and power."""
    return (_z(alpha) + norm_ppf(power)) * sd * math.sqrt(1 / n_per_arm + 1 / (n_per_arm * ratio))


# ----------------------------------------------------------------------------------------- proportions
def power_two_proportions(n_per_arm: float, p_control: float, p_treatment: float,
                          alpha: float = 0.05) -> float:
    """Power of the pooled two-proportion z-test (two-sided), equal arms."""
    d = abs(p_treatment - p_control)
    pbar = (p_control + p_treatment) / 2
    se0 = math.sqrt(2 * pbar * (1 - pbar) / n_per_arm)
    se1 = math.sqrt((p_control * (1 - p_control) + p_treatment * (1 - p_treatment)) / n_per_arm)
    za = _z(alpha)
    return norm_cdf((d - za * se0) / se1) + norm_cdf((-d - za * se0) / se1)


def sample_size_two_proportions(p_control: float, mde: float, alpha: float = 0.05,
                                power: float = 0.8) -> int:
    """Per-arm n: [z_a sqrt(2 pbar qbar) + z_b sqrt(p1 q1 + p2 q2)]^2 / mde^2 (absolute mde)."""
    p2 = p_control + mde
    if not 0 < p2 < 1:
        raise ValueError("p_control + mde must lie in (0, 1)")
    pbar = (p_control + p2) / 2
    za, zb = _z(alpha), norm_ppf(power)
    num = za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p_control * (1 - p_control)
                                                                   + p2 * (1 - p2))
    return int(math.ceil(num ** 2 / mde ** 2))


def mde_two_proportions(n_per_arm: float, p_control: float, alpha: float = 0.05,
                        power: float = 0.8) -> float:
    """Smallest absolute lift detectable with the given power (bisection on the power function)."""
    lo, hi = 1e-9, 1 - p_control - 1e-9
    if power_two_proportions(n_per_arm, p_control, p_control + hi, alpha) < power:
        return float("nan")
    for _ in range(100):
        mid = (lo + hi) / 2
        if power_two_proportions(n_per_arm, p_control, p_control + mid, alpha) < power:
            lo = mid
        else:
            hi = mid
    return hi


def sample_size_two_rates(rate_control: float, rate_ratio: float, alpha: float = 0.05,
                          power: float = 0.8, exposure: float = 1.0) -> int:
    """Per-arm units for a Poisson rate ratio (Wald test on log RR, equal exposure)."""
    za, zb = _z(alpha), norm_ppf(power)
    var_unit = (1 / rate_control + 1 / (rate_control * rate_ratio)) / exposure
    return int(math.ceil((za + zb) ** 2 * var_unit / math.log(rate_ratio) ** 2))


# --------------------------------------------------------------------------------------- simulation
def simulated_power(gen, test, reps: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Monte Carlo rejection rate of ``test(*gen(rng))`` with its Monte Carlo standard error.

    ``gen(rng)`` returns the arguments for ``test``; ``test`` returns a :class:`StatResult`.
    Under the null this estimates the Type I error; under an alternative, power.
    """
    rng = np.random.default_rng(seed)
    rej = 0
    for _ in range(reps):
        r = test(*gen(rng))
        rej += int(r.p_value is not None and r.p_value < alpha)
    p = rej / reps
    return {"rate": p, "mc_se": math.sqrt(p * (1 - p) / reps), "reps": reps, "seed": seed}


# ------------------------------------------------------------------------------------------ clusters
def design_effect(cluster_size: float, icc: float, cv_cluster_size: float = 0.0) -> float:
    """Variance inflation from cluster randomization: 1 + ((1 + cv^2) m - 1) ICC (Eldridge et al.)."""
    return 1 + ((1 + cv_cluster_size ** 2) * cluster_size - 1) * icc


def icc_oneway(y, clusters) -> float:
    """One-way ANOVA estimator of the intraclass correlation (unequal cluster sizes allowed)."""
    df = pd.DataFrame({"y": np.asarray(y, float), "g": np.asarray(clusters)}).dropna()
    grp = df.groupby("g")["y"]
    sizes, means = grp.size(), grp.mean()
    k, n = len(sizes), len(df)
    if k < 2 or n <= k:
        raise ValueError("need at least 2 clusters and more rows than clusters")
    grand = df["y"].mean()
    msb = float((sizes * (means - grand) ** 2).sum() / (k - 1))
    msw = float(((df["y"] - df["g"].map(means)) ** 2).sum() / (n - k))
    n0 = (n - float((sizes ** 2).sum()) / n) / (k - 1)
    denom = msb + (n0 - 1) * msw
    return max(0.0, (msb - msw) / denom) if denom > 0 else 0.0


# ---------------------------------------------------------------------------------------------- CUPED
def cuped_theta(y, x) -> float:
    """theta = Cov(Y, X) / Var(X), pooling all arms (X must be pre-treatment)."""
    yv, xv = np.asarray(y, float), np.asarray(x, float)
    vx = xv.var(ddof=1)
    if vx == 0:
        raise ValueError("pre-period covariate is constant; CUPED cannot reduce variance")
    return float(np.cov(yv, xv, ddof=1)[0, 1] / vx)


def cuped_effect(y_treatment, x_treatment, y_control, x_control, alpha: float = 0.05,
                 theta: float | None = None, covariate_is_pre_treatment: bool = True) -> StatResult:
    """CUPED: Welch test on Y - theta (X - mean X).

    theta is estimated on the pooled sample (arm-blind) unless supplied, e.g. from a pre-experiment
    window. Because X is measured before randomization, E[X_T] = E[X_C] and the estimand is unchanged;
    the variance falls by about rho^2.
    """
    if not covariate_is_pre_treatment:
        raise ValueError("CUPED requires a covariate measured before treatment; a post-treatment "
                         "covariate can absorb part of the effect and bias the estimate")
    yt, xt = np.asarray(y_treatment, float), np.asarray(x_treatment, float)
    yc, xc = np.asarray(y_control, float), np.asarray(x_control, float)
    okt, okc = ~(np.isnan(yt) | np.isnan(xt)), ~(np.isnan(yc) | np.isnan(xc))
    yt, xt, yc, xc = yt[okt], xt[okt], yc[okc], xc[okc]
    y_all, x_all = np.r_[yt, yc], np.r_[xt, xc]
    th = cuped_theta(y_all, x_all) if theta is None else float(theta)
    xbar = x_all.mean()
    raw = welch_t(yt, yc, alpha)
    res = welch_t(yt - th * (xt - xbar), yc - th * (xc - xbar), alpha)
    res.test = "cuped_welch"
    var_raw, var_adj = y_all.var(ddof=1), (y_all - th * (x_all - xbar)).var(ddof=1)
    res.details.update({"theta": th, "unadjusted_estimate": raw.estimate, "unadjusted_se": raw.details["se"],
                        "variance_reduction": 1 - var_adj / var_raw, "se_ratio": res.details["se"]
                        / raw.details["se"], "theta_source": "pooled" if theta is None else "supplied"})
    bal = welch_t(xt, xc, alpha)
    res.check("pre_covariate_balanced", bal.p_value >= 0.001, f"covariate balance p = {bal.p_value:.3g}",
              "pre-period covariate differs between arms (p < 0.001): randomization or logging may be broken")
    return res


# -------------------------------------------------------------------------------------------------- SRM
def srm_check(observed, expected_shares, threshold: float = 0.001) -> dict:
    """Sample-ratio-mismatch chi-square goodness-of-fit test on arm counts.

    A tiny p-value (default < 0.001) means assignment or logging is broken; effects should not be
    trusted until the cause is found.
    """
    obs = np.asarray(observed, float)
    sh = np.asarray(expected_shares, float)
    if obs.shape != sh.shape or obs.size < 2:
        raise ValueError("observed counts and expected shares must align (>= 2 arms)")
    if abs(sh.sum() - 1) > 1e-6:
        raise ValueError("expected shares must sum to 1")
    exp = obs.sum() * sh
    stat = float(((obs - exp) ** 2 / exp).sum())
    p = float(chi2_sf(stat, obs.size - 1))
    return {"chi2": stat, "df": obs.size - 1, "p_value": p, "srm_detected": p < threshold,
            "threshold": threshold, "observed": obs.astype(int).tolist(), "expected": exp.tolist(),
            "observed_share": (obs / obs.sum()).tolist(), "expected_share": sh.tolist()}


# ---------------------------------------------------------------------------------------- multiplicity
def bonferroni(pvalues) -> np.ndarray:
    """Bonferroni-adjusted p-values min(1, m p) (controls FWER)."""
    p = np.asarray(pvalues, float)
    return np.minimum(1.0, p * p.size)


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values (controls FWER, uniformly more powerful than Bonferroni)."""
    p = np.asarray(pvalues, float)
    m = p.size
    order = np.argsort(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(1.0, adj)
    return out


def benjamini_hochberg(pvalues) -> np.ndarray:
    """Benjamini-Hochberg step-up adjusted p-values (controls FDR under independence/PRDS)."""
    p = np.asarray(pvalues, float)
    m = p.size
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(1.0, adj)
    return out


def adjust_pvalues(pvalues, method: str = "holm") -> np.ndarray:
    """Dispatch to holm / bonferroni / bh."""
    funcs = {"holm": holm, "bonferroni": bonferroni, "bh": benjamini_hochberg}
    if method not in funcs:
        raise ValueError(f"unknown multiplicity method {method!r}")
    return funcs[method](pvalues)
