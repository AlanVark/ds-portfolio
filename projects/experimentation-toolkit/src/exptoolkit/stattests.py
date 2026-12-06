"""Hypothesis tests. Each returns a :class:`StatResult` with estimate, CI, p-value and assumption checks.

Convention: the first sample is the treatment, the second the control; estimates are treatment minus
control (or treatment / control for ratios). Missing values (NaN) are dropped with a warning: complete-case
analysis is unbiased only if outcomes are missing completely at random.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .distributions import (
    binom_cdf,
    chi2_sf,
    log_comb,
    norm_ppf,
    norm_sf,
    t_ppf,
    t_two_sided_p,
)
from .results import DesignError, StatResult


# ------------------------------------------------------------------------------------------- helpers
def _st_clean(x, label: str, warns: list, min_n: int = 2) -> np.ndarray:
    a = np.asarray(x, dtype=float).ravel()
    miss = int(np.isnan(a).sum())
    if miss:
        warns.append(f"{label}: {miss} missing outcome(s) dropped (complete-case; unbiased only if MCAR)")
        a = a[~np.isnan(a)]
    if not np.isfinite(a).all():
        raise ValueError(f"{label}: infinite values")
    if a.size < min_n:
        raise ValueError(f"{label}: need at least {min_n} non-missing observations, got {a.size}")
    return a


def _st_skew(x: np.ndarray) -> float:
    s = x.std()
    if s == 0:
        return 0.0
    return float(np.mean(((x - x.mean()) / s) ** 3))


def _st_normality_check(res: StatResult, x: np.ndarray, label: str) -> None:
    g1 = _st_skew(x)
    need = 25.0 * g1 * g1
    res.check(f"sampling_normality_{label}", x.size >= need,
              f"n={x.size}, skewness={g1:.2f}, Cochran rule needs n >= 25*skew^2 = {need:.0f}",
              f"{label}: n={x.size} < 25*skew^2={need:.0f} (Cochran's rule); the t approximation may be "
              "poor for this skewed outcome - confirm with bootstrap_diff or permutation_test")


def _st_relative(m1: float, m2: float, var_m1: float, var_m2: float, q: float) -> dict:
    """Relative lift m1/m2 - 1 with a delta-method CI (normal critical value q)."""
    if m2 == 0:
        return {}
    rel = m1 / m2 - 1.0
    se = math.sqrt(var_m1 / m2 ** 2 + m1 ** 2 * var_m2 / m2 ** 4)
    return {"relative_lift": rel, "relative_ci_low": rel - q * se, "relative_ci_high": rel + q * se}


def rank_average(x) -> tuple[np.ndarray, np.ndarray]:
    """Ranks (1-based) with ties given their average rank, plus the size of every tie group."""
    a = np.asarray(x, dtype=float)
    order = np.argsort(a, kind="mergesort")
    xs = a[order]
    new = np.r_[True, xs[1:] != xs[:-1]]
    starts = np.flatnonzero(new)
    ends = np.r_[starts[1:], a.size]
    avg = (starts + ends - 1) / 2.0 + 1.0
    ranks = np.empty(a.size)
    ranks[order] = avg[np.cumsum(new) - 1]
    return ranks, ends - starts


def trimmed_mean(x, trim: float = 0.1) -> float:
    """Mean after removing floor(trim * n) observations from each tail."""
    a = np.sort(np.asarray(x, dtype=float))
    g = int(math.floor(trim * a.size))
    return float(a[g:a.size - g].mean())


# ----------------------------------------------------------------------------------- t-type tests
def welch_t(treatment, control, alpha: float = 0.05) -> StatResult:
    """Welch's unequal-variance t-test for a difference in means (the default for A/B metrics)."""
    warns: list = []
    a, b = _st_clean(treatment, "treatment", warns), _st_clean(control, "control", warns)
    n1, n2 = a.size, b.size
    m1, m2 = float(a.mean()), float(b.mean())
    s1, s2 = a.var(ddof=1) / n1, b.var(ddof=1) / n2
    se = math.sqrt(s1 + s2)
    if se == 0:
        raise ValueError("both samples are constant; the t statistic is undefined")
    df = (s1 + s2) ** 2 / (s1 ** 2 / (n1 - 1) + s2 ** 2 / (n2 - 1))
    diff = m1 - m2
    t = diff / se
    q = t_ppf(1 - alpha / 2, df)
    res = StatResult("welch_t", "difference_in_means", diff, diff - q * se, diff + q * se,
                     t_two_sided_p(t, df), t, df, alpha, {"treatment": n1, "control": n2}, warnings=warns,
                     details={"mean_treatment": m1, "mean_control": m2, "se": se,
                              **_st_relative(m1, m2, s1, s2, norm_ppf(1 - alpha / 2))})
    res.check("independent_samples", True, "assumed by design (unit-level randomization)")
    _st_normality_check(res, a, "treatment")
    _st_normality_check(res, b, "control")
    return res


def student_t(treatment, control, alpha: float = 0.05) -> StatResult:
    """Student's pooled-variance t-test. Valid only under equal variances (or equal group sizes)."""
    warns: list = []
    a, b = _st_clean(treatment, "treatment", warns), _st_clean(control, "control", warns)
    n1, n2 = a.size, b.size
    v1, v2 = a.var(ddof=1), b.var(ddof=1)
    df = n1 + n2 - 2
    sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / df
    se = math.sqrt(sp2 * (1 / n1 + 1 / n2))
    if se == 0:
        raise ValueError("both samples are constant; the t statistic is undefined")
    diff = float(a.mean() - b.mean())
    t = diff / se
    q = t_ppf(1 - alpha / 2, df)
    res = StatResult("student_t", "difference_in_means", diff, diff - q * se, diff + q * se,
                     t_two_sided_p(t, df), t, float(df), alpha, {"treatment": n1, "control": n2},
                     warnings=warns, details={"pooled_sd": math.sqrt(sp2), "se": se})
    vr = max(v1, v2) / max(min(v1, v2), 1e-300)
    nr = max(n1, n2) / min(n1, n2)
    res.check("equal_variances", vr <= 2.0 or nr <= 1.25,
              f"variance ratio {vr:.2f}, size ratio {nr:.2f}",
              f"variance ratio {vr:.2f} with unbalanced groups (size ratio {nr:.2f}): pooled t is "
              "miscalibrated - use welch_t")
    _st_normality_check(res, a, "treatment")
    _st_normality_check(res, b, "control")
    return res


def paired_t(treatment, control, alpha: float = 0.05, ids_treatment=None, ids_control=None) -> StatResult:
    """Paired t-test on within-pair differences (pre/post on the same unit, or matched pairs).

    Pairs are aligned by ``ids_*`` when given; otherwise the two arrays must already be aligned and of
    equal length. Refuses (``DesignError``) when the data are not paired.
    """
    warns: list = []
    a = np.asarray(treatment, dtype=float).ravel()
    b = np.asarray(control, dtype=float).ravel()
    if ids_treatment is not None or ids_control is not None:
        if ids_treatment is None or ids_control is None:
            raise DesignError("paired_t needs ids for both samples to align pairs")
        sa, sb = pd.Series(a, index=list(ids_treatment)), pd.Series(b, index=list(ids_control))
        if sa.index.has_duplicates or sb.index.has_duplicates:
            raise DesignError("paired_t: duplicate pair ids - data are not one-to-one pairs")
        joined = pd.concat([sa.rename("a"), sb.rename("b")], axis=1, join="inner")
        unmatched = len(sa) + len(sb) - 2 * len(joined)
        if len(joined) == 0:
            raise DesignError("paired_t: no matching pair ids - data are unpaired; use welch_t")
        if unmatched:
            warns.append(f"{unmatched} unit(s) without a partner dropped")
        a, b = joined["a"].to_numpy(float), joined["b"].to_numpy(float)
    elif a.size != b.size:
        raise DesignError(f"paired test on unpaired data: sample sizes differ ({a.size} vs {b.size}); "
                          "use welch_t for independent samples")
    ok = ~(np.isnan(a) | np.isnan(b))
    if (~ok).any():
        warns.append(f"{int((~ok).sum())} pair(s) with a missing value dropped (complete pairs only)")
    a, b = a[ok], b[ok]
    if a.size < 2:
        raise ValueError("paired_t needs at least 2 complete pairs")
    d = a - b
    n = d.size
    se = float(d.std(ddof=1) / math.sqrt(n))
    if se == 0:
        raise ValueError("all paired differences are identical; the t statistic is undefined")
    md = float(d.mean())
    t = md / se
    q = t_ppf(1 - alpha / 2, n - 1)
    rho = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    res = StatResult("paired_t", "mean_paired_difference", md, md - q * se, md + q * se,
                     t_two_sided_p(t, n - 1), t, float(n - 1), alpha, {"pairs": n}, warnings=warns,
                     details={"se": se, "within_pair_correlation": rho})
    res.check("pairs_aligned", True, f"{n} complete pairs")
    _st_normality_check(res, d, "differences")
    return res


# ----------------------------------------------------------------------------- proportions / tables
def two_proportion_z(x_treatment: int, n_treatment: int, x_control: int, n_control: int,
                     alpha: float = 0.05, pooled: bool = True) -> StatResult:
    """Two-sample z-test for proportions (pooled SE under H0, or unpooled); Wald CI is always unpooled."""
    for x, n, lab in ((x_treatment, n_treatment, "treatment"), (x_control, n_control, "control")):
        if n <= 0 or x < 0 or x > n:
            raise ValueError(f"{lab}: need 0 <= successes <= n and n > 0 (got {x}/{n})")
    x1, n1, x2, n2 = int(x_treatment), int(n_treatment), int(x_control), int(n_control)
    p1, p2 = x1 / n1, x2 / n2
    diff = p1 - p2
    pbar = (x1 + x2) / (n1 + n2)
    se_u = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    se_p = math.sqrt(pbar * (1 - pbar) * (1 / n1 + 1 / n2))
    se_t = se_p if pooled else se_u
    warns: list = []
    if se_t == 0:
        z, p = 0.0, 1.0
        warns.append("no variation in either arm (all 0 or all 1); test is uninformative")
    else:
        z = diff / se_t
        p = 2 * norm_sf(abs(z))
    q = norm_ppf(1 - alpha / 2)
    res = StatResult("two_proportion_z" + ("" if pooled else "_unpooled"), "difference_in_proportions",
                     diff, diff - q * se_u, diff + q * se_u, p, z, None, alpha,
                     {"treatment": n1, "control": n2}, warnings=warns,
                     details={"p_treatment": p1, "p_control": p2, "se_test": se_t, "se_ci": se_u,
                              "pooled": pooled,
                              **_st_relative(p1, p2, p1 * (1 - p1) / n1, p2 * (1 - p2) / n2, q)})
    min_exp = min(n1 * pbar, n1 * (1 - pbar), n2 * pbar, n2 * (1 - pbar))
    res.check("expected_cells_ge_5", min_exp >= 5, f"smallest expected cell count {min_exp:.1f}",
              f"smallest expected cell count is {min_exp:.1f} (< 5): the normal approximation is unreliable "
              "- use fisher_exact")
    if se_u == 0:
        res.warnings.append("Wald CI has zero width (an arm is all 0 or all 1); use fisher_exact's CI")
    return res


def fisher_exact(table, alpha: float = 0.05) -> StatResult:
    """Fisher's exact test for a 2x2 table [[succ_t, fail_t], [succ_c, fail_c]] (two-sided).

    Estimate: difference in proportions with an Agresti-Caffo interval (add one success and one failure
    to each arm), which keeps near-nominal coverage at small n.
    """
    t = np.asarray(table, dtype=float)
    if t.shape != (2, 2) or (t < 0).any() or (t % 1 != 0).any():
        raise ValueError("fisher_exact needs a 2x2 table of non-negative integer counts")
    a, b, c, d = (int(v) for v in t.ravel())
    r1, c1, n = a + b, a + c, a + b + c + d
    if r1 == 0 or c + d == 0:
        raise ValueError("each row (arm) needs at least one observation")
    lo, hi = max(0, r1 + c1 - n), min(r1, c1)
    ks = np.arange(lo, hi + 1)
    lp = np.array([log_comb(c1, k) + log_comb(n - c1, r1 - k) - log_comb(n, r1) for k in ks])
    pmf = np.exp(lp)
    p_obs = pmf[a - lo]
    p = float(min(1.0, pmf[pmf <= p_obs * (1 + 1e-7)].sum()))
    n1, n2 = a + b, c + d
    diff = a / n1 - c / n2
    pa, pc = (a + 1) / (n1 + 2), (c + 1) / (n2 + 2)
    se = math.sqrt(pa * (1 - pa) / (n1 + 2) + pc * (1 - pc) / (n2 + 2))
    q = norm_ppf(1 - alpha / 2)
    ac = pa - pc
    haldane = 0.5 if min(a, b, c, d) == 0 else 0.0
    odds = ((a + haldane) * (d + haldane)) / ((b + haldane) * (c + haldane))
    res = StatResult("fisher_exact", "difference_in_proportions", diff, max(-1.0, ac - q * se),
                     min(1.0, ac + q * se), p, None, None, alpha, {"treatment": n1, "control": n2},
                     details={"odds_ratio": odds, "ci_method": "agresti_caffo"})
    res.check("exact_conditional", True, "exact under fixed margins; no large-sample approximation")
    return res


def chi2_independence(table, alpha: float = 0.05, correction: bool = False) -> StatResult:
    """Pearson chi-square test of independence for an r x c table (Yates correction optional for 2x2)."""
    o = np.asarray(table, dtype=float)
    if o.ndim != 2 or min(o.shape) < 2 or (o < 0).any():
        raise ValueError("chi2_independence needs an r x c (r, c >= 2) table of non-negative counts")
    rs, cs, n = o.sum(1), o.sum(0), o.sum()
    if (rs == 0).any() or (cs == 0).any():
        raise ValueError("every row and column of the table needs a positive total")
    e = np.outer(rs, cs) / n
    if correction and o.shape == (2, 2):
        stat = float((((np.abs(o - e) - 0.5).clip(min=0)) ** 2 / e).sum())
    else:
        stat = float(((o - e) ** 2 / e).sum())
    df = (o.shape[0] - 1) * (o.shape[1] - 1)
    v = math.sqrt(stat / (n * (min(o.shape) - 1)))
    res = StatResult("chi2_independence", "cramers_v", v, None, None, chi2_sf(stat, df), stat, float(df),
                     alpha, {"total": int(n)}, details={"expected": e.tolist(), "yates": correction})
    small = float((e < 5).mean())
    res.check("cochran_expected_counts", e.min() >= 1 and small <= 0.2,
              f"min expected {e.min():.2f}; {small:.0%} of cells < 5",
              f"expected counts too small (min {e.min():.2f}, {small:.0%} of cells < 5): the chi-square "
              "approximation is unreliable - use fisher_exact (2x2) or a permutation test")
    return res


def mcnemar(table, alpha: float = 0.05, method: str = "auto") -> StatResult:
    """McNemar test for paired binary outcomes.

    ``table`` = [[both_yes, A_yes_B_no], [A_no_B_yes, both_no]]. Estimate: p_A - p_B = (b - c) / n.
    ``method``: "exact" (binomial on discordant pairs), "cc" (continuity-corrected chi-square) or "auto"
    (exact when b + c < 25). Both p-values are always reported in ``details``.
    """
    t = np.asarray(table, dtype=float)
    if t.shape != (2, 2) or (t < 0).any():
        raise ValueError("mcnemar needs a 2x2 table of paired counts")
    b, c, n = int(t[0, 1]), int(t[1, 0]), int(t.sum())
    if n == 0:
        raise ValueError("empty table")
    m = b + c
    p_exact = 1.0 if m == 0 else min(1.0, 2 * binom_cdf(min(b, c), m, 0.5))
    stat_cc = 0.0 if m == 0 else max(abs(b - c) - 1, 0) ** 2 / m
    p_cc = chi2_sf(stat_cc, 1) if m else 1.0
    use = method if method != "auto" else ("exact" if m < 25 else "cc")
    if use not in ("exact", "cc"):
        raise ValueError("method must be 'auto', 'exact' or 'cc'")
    diff = (b - c) / n
    se = math.sqrt(max(m - (b - c) ** 2 / n, 0.0)) / n
    q = norm_ppf(1 - alpha / 2)
    res = StatResult(f"mcnemar_{use}", "difference_in_paired_proportions", diff, diff - q * se,
                     diff + q * se, p_exact if use == "exact" else p_cc, stat_cc if use == "cc" else None,
                     1.0 if use == "cc" else None, alpha, {"pairs": n, "discordant": m},
                     details={"p_exact": p_exact, "p_cc": p_cc, "chi2_cc": stat_cc, "b": b, "c": c})
    res.check("discordant_pairs_ge_25", m >= 25 or use == "exact", f"{m} discordant pairs",
              f"only {m} discordant pairs: chi-square approximation unreliable, use method='exact'")
    return res


# --------------------------------------------------------------------------------- nonparametric
def mann_whitney_u(treatment, control, alpha: float = 0.05, continuity: bool = True) -> StatResult:
    """Mann-Whitney U (Wilcoxon rank-sum) with tie-corrected normal approximation.

    Estimand: rank-biserial correlation r = P(T > C) - P(T < C) = 2 U_T / (n_T n_C) - 1, with a
    Hanley-McNeil interval. It tests stochastic ordering, not a difference in means.
    """
    warns: list = []
    a, b = _st_clean(treatment, "treatment", warns, 1), _st_clean(control, "control", warns, 1)
    n1, n2 = a.size, b.size
    big_n = n1 + n2
    ranks, ties = rank_average(np.r_[a, b])
    u1 = float(ranks[:n1].sum() - n1 * (n1 + 1) / 2)
    mu = n1 * n2 / 2
    tie_term = float((ties ** 3 - ties).sum()) / (big_n * (big_n - 1))
    var = n1 * n2 / 12 * ((big_n + 1) - tie_term)
    if var <= 0:
        z, p = 0.0, 1.0
        warns.append("all observations are tied; the test is uninformative")
    else:
        num = u1 - mu
        if continuity:
            num = math.copysign(max(abs(num) - 0.5, 0.0), num)
        z = num / math.sqrt(var)
        p = 2 * norm_sf(abs(z))
    auc = u1 / (n1 * n2)
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    se_auc = math.sqrt(max(auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n2 - 1) * (q2 - auc ** 2), 0)
                       / (n1 * n2))
    zq = norm_ppf(1 - alpha / 2)
    r = 2 * auc - 1
    res = StatResult("mann_whitney_u", "rank_biserial_correlation", r,
                     max(-1.0, 2 * (auc - zq * se_auc) - 1), min(1.0, 2 * (auc + zq * se_auc) - 1), p, z,
                     None, alpha, {"treatment": n1, "control": n2}, warnings=warns,
                     details={"U_treatment": u1, "prob_superiority": auc,
                              "interpretation": "tests stochastic ordering P(T>C) vs P(T<C), not means"})
    res.check("normal_approx_n_ge_10", min(n1, n2) >= 10, f"n = ({n1}, {n2})",
              "fewer than 10 observations in an arm: prefer an exact or permutation test")
    tied_share = 1 - ties.size / big_n
    res.check("ties_not_dominant", tied_share <= 0.5, f"{tied_share:.0%} of observations share a value",
              f"{tied_share:.0%} of observations are tied (e.g. zero-inflated): U mainly tests P(Y > 0)")
    return res


def bootstrap_diff(treatment, control, stat: str = "mean", n_boot: int = 2000, seed: int = 0,
                   alpha: float = 0.05, trim: float = 0.1) -> StatResult:
    """Nonparametric bootstrap of stat(T) - stat(C), resampling within arm.

    CI: percentile. p-value: shift method, P(|boot - est| >= |est|), with the (1 + count)/(B + 1) rule.
    """
    warns: list = []
    a, b = _st_clean(treatment, "treatment", warns), _st_clean(control, "control", warns)
    funcs = {"mean": lambda m: m.mean(1), "median": lambda m: np.median(m, 1),
             "trimmed": lambda m: _st_trim_rows(m, trim)}
    if stat not in funcs:
        raise ValueError("stat must be 'mean', 'median' or 'trimmed'")
    f = funcs[stat]
    est = float(f(a[None, :])[0] - f(b[None, :])[0])
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    chunk = max(1, min(n_boot, 4_000_000 // max(a.size, b.size)))
    for s in range(0, n_boot, chunk):
        k = min(chunk, n_boot - s)
        out[s:s + k] = (f(a[rng.integers(0, a.size, (k, a.size))])
                        - f(b[rng.integers(0, b.size, (k, b.size))]))
    lo, hi = np.quantile(out, [alpha / 2, 1 - alpha / 2])
    p = (1 + int((np.abs(out - est) >= abs(est) - 1e-12).sum())) / (n_boot + 1)
    res = StatResult(f"bootstrap_{stat}_diff", f"difference_in_{stat}s", est, float(lo), float(hi), p,
                     None, None, alpha, {"treatment": a.size, "control": b.size}, warnings=warns,
                     details={"n_boot": n_boot, "seed": seed, "boot_se": float(out.std(ddof=1)),
                              "ci_method": "percentile"})
    res.check("enough_resamples", n_boot >= 1000, f"B = {n_boot}",
              f"only {n_boot} bootstrap resamples: tail quantiles are noisy")
    return res


def _st_trim_rows(m: np.ndarray, trim: float) -> np.ndarray:
    s = np.sort(m, axis=1)
    g = int(math.floor(trim * m.shape[1]))
    return s[:, g:m.shape[1] - g].mean(1)


def permutation_test(treatment, control, n_perm: int = 5000, seed: int = 0, alpha: float = 0.05,
                     n_boot: int = 2000) -> StatResult:
    """Randomization test of the sharp null (no effect for any unit) using the difference in means.

    p = (1 + #{|perm diff| >= |observed|}) / (n_perm + 1). CI from a percentile bootstrap (reported as
    such); the randomization p-value itself is exact up to Monte Carlo error.
    """
    warns: list = []
    a, b = _st_clean(treatment, "treatment", warns), _st_clean(control, "control", warns)
    pooled = np.r_[a, b]
    big_n, n1 = pooled.size, a.size
    total = pooled.sum()
    obs = float(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    count = 0
    chunk = max(1, min(n_perm, 2_000_000 // big_n))
    base = np.tile(np.arange(big_n), (chunk, 1))
    done = 0
    while done < n_perm:
        k = min(chunk, n_perm - done)
        idx = rng.permuted(base[:k], axis=1)[:, :n1]
        s1 = pooled[idx].sum(1)
        d = s1 / n1 - (total - s1) / (big_n - n1)
        count += int((np.abs(d) >= abs(obs) - 1e-12).sum())
        done += k
    p = (1 + count) / (n_perm + 1)
    boot = bootstrap_diff(a, b, "mean", n_boot, seed + 1, alpha)
    res = StatResult("permutation_mean_diff", "difference_in_means", obs, boot.ci_low, boot.ci_high, p,
                     None, None, alpha, {"treatment": n1, "control": big_n - n1}, warnings=warns,
                     details={"n_perm": n_perm, "seed": seed, "p_mc_se": math.sqrt(p * (1 - p) / n_perm),
                              "ci_method": "percentile bootstrap"})
    res.check("exchangeable_units", True, "valid when units were individually randomized")
    return res


def yuen_trimmed(treatment, control, trim: float = 0.1, alpha: float = 0.05) -> StatResult:
    """Yuen-Welch test for a difference in trimmed means (winsorized variances)."""
    warns: list = []
    a, b = _st_clean(treatment, "treatment", warns, 4), _st_clean(control, "control", warns, 4)
    parts = [_st_yuen_parts(x, trim) for x in (a, b)]
    (tm1, d1, h1, mode1), (tm2, d2, h2, mode2) = parts
    diff = tm1 - tm2
    res_kw = {"alpha": alpha, "n": {"treatment": a.size, "control": b.size}, "warnings": warns,
              "details": {"trim": trim, "trimmed_mean_treatment": tm1, "trimmed_mean_control": tm2,
                          "modal_share_treatment": mode1, "modal_share_control": mode2}}
    degenerate = d1 + d2 == 0 or min(mode1, mode2) > 1 - 2 * trim
    if degenerate:
        res = StatResult("yuen_trimmed", "difference_in_trimmed_means", diff, None, None, None, **res_kw)
        res.check("trimmed_sample_not_constant", False,
                  f"modal value covers {mode1:.0%} / {mode2:.0%} of the arms",
                  f"trimmed mean is degenerate: one value covers > {1 - 2 * trim:.0%} of each arm "
                  "(zero-inflated outcome); the trimmed comparison carries no information - use the "
                  "bootstrap or a capped mean instead")
        return res
    se = math.sqrt(d1 + d2)
    df = (d1 + d2) ** 2 / (d1 ** 2 / (h1 - 1) + d2 ** 2 / (h2 - 1))
    t = diff / se
    q = t_ppf(1 - alpha / 2, df)
    res = StatResult("yuen_trimmed", "difference_in_trimmed_means", diff, diff - q * se, diff + q * se,
                     t_two_sided_p(t, df), t, df, **res_kw)
    res.check("trimmed_sample_not_constant", True, f"modal share {max(mode1, mode2):.0%}")
    return res


def _st_yuen_parts(x: np.ndarray, trim: float):
    s = np.sort(x)
    n = s.size
    g = int(math.floor(trim * n))
    h = n - 2 * g
    tm = float(s[g:n - g].mean())
    w = s.copy()
    if g:
        w[:g] = s[g]
        w[n - g:] = s[n - g - 1]
    d = (n - 1) * w.var(ddof=1) / (h * (h - 1))
    _, counts = np.unique(s, return_counts=True)
    return tm, float(d), h, float(counts.max() / n)


# --------------------------------------------------------------------------------------- regression
def ols_fit(y, x, cov_type: str = "HC1", clusters=None) -> dict:
    """OLS with classical, HC1 (heteroskedasticity-robust) or CR1 (cluster-robust) covariance.

    HC1 = n/(n-k) (X'X)^-1 X' diag(e^2) X (X'X)^-1.
    CR1 = G/(G-1) (n-1)/(n-k) (X'X)^-1 [sum_g X_g' e_g e_g' X_g] (X'X)^-1, with t(G-1) reference.
    """
    yv = np.asarray(y, dtype=float).ravel()
    xm = np.asarray(x, dtype=float)
    if xm.ndim == 1:
        xm = xm[:, None]
    n, k = xm.shape
    if yv.size != n:
        raise ValueError("y and X have different numbers of rows")
    if n <= k:
        raise ValueError("need more observations than parameters")
    if np.linalg.matrix_rank(xm) < k:
        raise ValueError("design matrix is rank deficient (collinear regressors)")
    bread = np.linalg.inv(xm.T @ xm)
    beta = bread @ (xm.T @ yv)
    e = yv - xm @ beta
    n_clusters = None
    if cov_type == "classical":
        cov = (e @ e / (n - k)) * bread
        df = n - k
    elif cov_type == "HC1":
        xe = xm * e[:, None]
        cov = n / (n - k) * bread @ (xe.T @ xe) @ bread
        df = n - k
    elif cov_type == "CR1":
        if clusters is None:
            raise ValueError("cov_type='CR1' requires cluster labels")
        codes, uniq = pd.factorize(pd.Series(list(clusters) if not isinstance(clusters, np.ndarray)
                                             else clusters))
        n_clusters = len(uniq)
        if n_clusters < 2:
            raise ValueError("CR1 needs at least two clusters")
        s = np.zeros((n_clusters, k))
        np.add.at(s, codes, xm * e[:, None])
        c = n_clusters / (n_clusters - 1) * (n - 1) / (n - k)
        cov = c * bread @ (s.T @ s) @ bread
        df = n_clusters - 1
    else:
        raise ValueError("cov_type must be 'classical', 'HC1' or 'CR1'")
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))  # clip roundoff negatives when a cell is constant
    return {"beta": beta, "se": se, "cov": cov, "df": float(df), "n": n, "k": k,
            "n_clusters": n_clusters, "residuals": e}


def regression_test(y, treatment, covariates=None, clusters=None, cov_type: str = "HC1",
                    alpha: float = 0.05, covariate_names=None) -> StatResult:
    """Treatment effect from y = a + tau * D + b'(X - mean X) + e with robust or cluster-robust SEs.

    Covariates must be measured before treatment; centring keeps tau the average effect.
    """
    warns: list = []
    yv = np.asarray(y, dtype=float).ravel()
    d = np.asarray(treatment, dtype=float).ravel()
    cols = [np.ones_like(yv), d]
    names = ["intercept", "treatment"]
    if covariates is not None:
        cm = np.asarray(covariates, dtype=float)
        cm = cm[:, None] if cm.ndim == 1 else cm
        cols += [cm[:, j] for j in range(cm.shape[1])]
        names += list(covariate_names or [f"x{j}" for j in range(cm.shape[1])])
    xm = np.column_stack(cols)
    ok = ~(np.isnan(yv) | np.isnan(xm).any(1))
    if (~ok).any():
        warns.append(f"{int((~ok).sum())} row(s) with missing outcome/covariate dropped (complete-case)")
    yv, xm = yv[ok], xm[ok]
    cl = None if clusters is None else np.asarray(clusters)[ok]
    if xm.shape[1] > 2:
        xm[:, 2:] = xm[:, 2:] - xm[:, 2:].mean(0)
    fit = ols_fit(yv, xm, cov_type, cl)
    tau, se, df = float(fit["beta"][1]), float(fit["se"][1]), fit["df"]
    t = tau / se if se > 0 else 0.0
    q = t_ppf(1 - alpha / 2, df)
    res = StatResult(f"ols_{cov_type.lower()}", "difference_in_means", tau, tau - q * se, tau + q * se,
                     t_two_sided_p(t, df) if se > 0 else 1.0, t, df, alpha,
                     {"rows": int(fit["n"]),
                      **({"clusters": fit["n_clusters"]} if fit["n_clusters"] else {})},
                     warnings=warns,
                     details={"coefficients": {nm: {"estimate": float(b), "se": float(s)}
                                               for nm, b, s in zip(names, fit["beta"], fit["se"])},
                              "cov_type": cov_type})
    if clusters is not None and cov_type != "CR1":
        res.check("cluster_se_used", False, "clusters supplied but not used",
                  "cluster labels supplied but cov_type is not CR1: SEs ignore within-cluster correlation")
    if cov_type == "CR1":
        g = fit["n_clusters"]
        res.check("enough_clusters", g >= 30, f"G = {g}",
                  f"only {g} clusters: CR1 with t(G-1) can still over-reject; consider a wild cluster "
                  "bootstrap or a cluster-level randomization test")
    return res


def cluster_means_welch(y, treatment, clusters, alpha: float = 0.05) -> StatResult:
    """Aggregate to cluster means and run Welch on clusters (valid for cluster-randomized designs)."""
    df = pd.DataFrame({"y": np.asarray(y, float), "d": np.asarray(treatment), "g": np.asarray(clusters)})
    if (df.groupby("g")["d"].nunique() > 1).any():
        raise DesignError("treatment varies within a cluster: not a cluster-randomized design")
    agg = df.groupby("g").agg(y=("y", "mean"), d=("d", "first"))
    res = welch_t(agg.loc[agg["d"] == 1, "y"], agg.loc[agg["d"] == 0, "y"], alpha)
    res.test = "cluster_means_welch"
    res.details["estimand_note"] = "cluster-weighted mean difference (each cluster counts once)"
    return res


# --------------------------------------------------------------------------------------- counts, ratios
def poisson_rate_test(counts_treatment, counts_control, exposure_treatment=None, exposure_control=None,
                      alpha: float = 0.05, overdispersion_threshold: float = 1.5) -> StatResult:
    """Compare event rates (events per unit exposure) between arms.

    Exact conditional test X_T | X_T + X_C ~ Bin(n, E_T / (E_T + E_C)) when counts look Poisson; if the
    Pearson dispersion exceeds the threshold, a quasi-Poisson Wald test (SE inflated by sqrt(phi)) is used.
    """
    warns: list = []
    xt = _st_clean(counts_treatment, "treatment", warns, 1)
    xc = _st_clean(counts_control, "control", warns, 1)
    if (xt < 0).any() or (xc < 0).any() or (xt % 1 != 0).any() or (xc % 1 != 0).any():
        raise ValueError("counts must be non-negative integers")
    et = np.ones_like(xt) if exposure_treatment is None else np.asarray(exposure_treatment, float).ravel()
    ec = np.ones_like(xc) if exposure_control is None else np.asarray(exposure_control, float).ravel()
    if et.size != xt.size or ec.size != xc.size or (et <= 0).any() or (ec <= 0).any():
        raise ValueError("exposures must be positive and match the counts")
    x1, x2, t1, t2 = float(xt.sum()), float(xc.sum()), float(et.sum()), float(ec.sum())
    l1, l2 = x1 / t1, x2 / t2
    dof = xt.size + xc.size - 2
    phi = None
    if dof > 0 and l1 > 0 and l2 > 0:
        pear = ((xt - l1 * et) ** 2 / (l1 * et)).sum() + ((xc - l2 * ec) ** 2 / (l2 * ec)).sum()
        phi = float(pear / dof)
    cc = 0.5 if min(x1, x2) == 0 else 0.0
    if cc:
        warns.append("zero events in an arm: 0.5 added to both counts for the rate-ratio CI")
    log_rr = math.log((x1 + cc) / t1) - math.log((x2 + cc) / t2)
    se = math.sqrt(1 / (x1 + cc) + 1 / (x2 + cc))
    q = norm_ppf(1 - alpha / 2)
    over = phi is not None and phi > overdispersion_threshold
    if over:
        se *= math.sqrt(phi)
        z = log_rr / se
        p = 2 * norm_sf(abs(z))
        name = "quasi_poisson_wald"
    else:
        n, pi0 = int(x1 + x2), t1 / (t1 + t2)
        z = None
        if n == 0:
            p = 1.0
        else:
            p = min(1.0, 2 * min(binom_cdf(x1, n, pi0), 1 - binom_cdf(x1 - 1, n, pi0)))
        name = "poisson_exact_conditional"
    scale = phi if over else 1.0
    se_diff = math.sqrt(scale * (l1 / t1 + l2 / t2))
    res = StatResult(name, "rate_ratio", math.exp(log_rr),
                     math.exp(log_rr - q * se), math.exp(log_rr + q * se), p, z, None, alpha,
                     {"treatment": xt.size, "control": xc.size}, warnings=warns,
                     details={"rate_treatment": l1, "rate_control": l2, "dispersion_phi": phi,
                              "rate_difference": l1 - l2, "rate_difference_ci_low": l1 - l2 - q * se_diff,
                              "rate_difference_ci_high": l1 - l2 + q * se_diff})
    if phi is None:
        res.check("equidispersion", True, "not checkable from totals only")
    else:
        res.check("equidispersion", not over, f"Pearson dispersion phi = {phi:.2f}",
                  f"counts are overdispersed (phi = {phi:.2f}): Poisson SEs would be too small; "
                  "quasi-Poisson SEs used")
    return res


def delta_ratio(num_treatment, den_treatment, num_control, den_control, alpha: float = 0.05) -> StatResult:
    """Difference of ratio metrics sum(num)/sum(den) per arm with delta-method variance.

    Inputs are per randomization unit (e.g. revenue and sessions per user). Var(R) ~=
    (1/n)[s_N^2/mu_D^2 - 2 mu_N s_ND/mu_D^3 + mu_N^2 s_D^2/mu_D^4].
    """
    parts = []
    for num, den, lab in ((num_treatment, den_treatment, "treatment"), (num_control, den_control, "control")):
        nv, dv = np.asarray(num, float).ravel(), np.asarray(den, float).ravel()
        if nv.size != dv.size:
            raise ValueError(f"{lab}: numerator and denominator lengths differ")
        if nv.size < 2:
            raise ValueError(f"{lab}: need at least 2 randomization units")
        md, mn = dv.mean(), nv.mean()
        if md <= 0:
            raise ValueError(f"{lab}: mean denominator must be positive")
        vn, vd = nv.var(ddof=1), dv.var(ddof=1)
        cnd = float(np.cov(nv, dv, ddof=1)[0, 1])
        r = mn / md
        var_r = (vn / md ** 2 - 2 * mn * cnd / md ** 3 + mn ** 2 * vd / md ** 4) / nv.size
        cv_den = math.sqrt(vd / nv.size) / md
        naive = math.sqrt(r * (1 - r) / dv.sum()) if 0 <= r <= 1 and (nv <= dv).all() else None
        parts.append((r, max(var_r, 0.0), nv.size, cv_den, naive))
    (r1, v1, n1, cv1, nai1), (r2, v2, n2, cv2, nai2) = parts
    diff = r1 - r2
    se = math.sqrt(v1 + v2)
    q = norm_ppf(1 - alpha / 2)
    z = diff / se if se > 0 else 0.0
    details = {"ratio_treatment": r1, "ratio_control": r2, "se": se}
    if r2 > 0 and r1 > 0:
        se_log = math.sqrt(v1 / r1 ** 2 + v2 / r2 ** 2)
        details.update({"relative_lift": r1 / r2 - 1, "relative_ci_low": r1 / r2 * math.exp(-q * se_log) - 1,
                        "relative_ci_high": r1 / r2 * math.exp(q * se_log) - 1})
    if nai1 is not None and nai2 is not None:
        details["naive_per_event_se"] = math.sqrt(nai1 ** 2 + nai2 ** 2)
    res = StatResult("delta_method_ratio", "difference_in_ratio_metrics", diff, diff - q * se, diff + q * se,
                     2 * norm_sf(abs(z)) if se > 0 else 1.0, z, None, alpha,
                     {"treatment": n1, "control": n2}, details=details)
    res.check("enough_units", min(n1, n2) >= 30, f"n = ({n1}, {n2}) randomization units",
              "fewer than 30 randomization units per arm: delta-method normal approximation is unreliable")
    res.check("stable_denominator", max(cv1, cv2) < 0.2, f"CV of mean denominator {max(cv1, cv2):.3f}",
              "denominator mean is noisy (CV >= 0.2): first-order delta method may be inaccurate")
    return res
