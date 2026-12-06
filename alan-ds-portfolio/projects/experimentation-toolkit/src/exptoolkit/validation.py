"""Monte Carlo validation suite: the scientific evidence that every test is calibrated and powered.

Each block fixes its seed (derived from ``ValidationConfig.seed``) so results are reproducible and can be
committed. Calibration is judged against the nominal alpha with the Monte Carlo SE under the null,
sqrt(alpha (1 - alpha) / reps): a rate within 3 such SEs is "calibrated".
"""
from __future__ import annotations

import hashlib
import json
import math
import time

import numpy as np

from .config import ValidationConfig
from .design import (
    adjust_pvalues,
    cuped_effect,
    power_two_means,
    power_two_proportions,
    srm_check,
)
from .distributions import norm_sf
from .sequential import peeking_simulation
from .simulate import (
    apply_missingness,
    sim_assignment_counts,
    sim_binary,
    sim_clustered,
    sim_continuous,
    sim_counts,
    sim_multiple_endpoints,
    sim_paired,
    sim_paired_binary,
    sim_ratio,
    sim_with_covariate,
)
from .stattests import (
    chi2_independence,
    cluster_means_welch,
    delta_ratio,
    fisher_exact,
    mann_whitney_u,
    mcnemar,
    paired_t,
    permutation_test,
    poisson_rate_test,
    regression_test,
    student_t,
    two_proportion_z,
    welch_t,
)


def _va_rate(rejections: int, reps: int, alpha: float | None = None) -> dict:
    p = rejections / reps
    out = {"rate": p, "mc_se": math.sqrt(max(p * (1 - p), 1e-12) / reps), "reps": reps}
    if alpha is not None:
        tol = 3 * math.sqrt(alpha * (1 - alpha) / reps)
        out["calibrated"] = abs(p - alpha) <= tol
        out["tolerance_3se"] = tol
    return out


def _va_loop(gen_test, reps: int, seed: int, alpha: float) -> int:
    rng = np.random.default_rng(seed)
    rej = 0
    for _ in range(reps):
        p = gen_test(rng)
        rej += int(p is not None and p < alpha)
    return rej


def type_one_error_suite(vc: ValidationConfig) -> list[dict]:
    """Null rejection rates for every test, including deliberately naive analyses."""
    n, a, r = vc.n_per_arm, vc.alpha, vc.reps
    g, m = vc.cluster_count, vc.cluster_size

    def welch_uneq(rng):
        t, c = sim_continuous(rng, n // 2, n, sd_ratio=2.0)
        return welch_t(t, c, a).p_value

    def student_uneq(rng):
        t, c = sim_continuous(rng, n // 2, n, sd_ratio=2.0)
        return student_t(t, c, a).p_value

    def welch_lognormal(rng):
        return welch_t(*sim_continuous(rng, n, n, dist="lognormal"), a).p_value

    def twoprop(rng):
        t, c = sim_binary(rng, n, n, 0.10)
        return two_proportion_z(int(t.sum()), n, int(c.sum()), n, a).p_value

    def fisher_small(rng):
        t, c = sim_binary(rng, 40, 40, 0.05)
        return fisher_exact([[t.sum(), 40 - t.sum()], [c.sum(), 40 - c.sum()]], a).p_value

    def chi2_3arm(rng):
        arms = [rng.random(n) < 0.2 for _ in range(3)]
        tab = [[x.sum(), n - x.sum()] for x in arms]
        return chi2_independence(tab, a).p_value

    def mwu(rng):
        return mann_whitney_u(*sim_continuous(rng, n, n), a).p_value

    def paired(rng):
        return paired_t(*sim_paired(rng, n, 0.0, 0.6), a).p_value

    def mcn(rng):
        return mcnemar(sim_paired_binary(rng, n, 0.3, 0.0, 0.5), a).p_value

    def pois(rng):
        xt, xc, et, ec = sim_counts(rng, n, n, 2.0)
        return poisson_rate_test(xt, xc, et, ec, a).p_value

    def pois_overdisp_naive(rng):
        xt, xc, et, ec = sim_counts(rng, n, n, 2.0, dispersion=1.0)
        return poisson_rate_test(xt, xc, et, ec, a, overdispersion_threshold=math.inf).p_value

    def pois_overdisp_quasi(rng):
        xt, xc, et, ec = sim_counts(rng, n, n, 2.0, dispersion=1.0)
        return poisson_rate_test(xt, xc, et, ec, a).p_value

    def ratio_delta(rng):
        return delta_ratio(*sim_ratio(rng, n, n), a).p_value

    def ratio_naive(rng):
        res = delta_ratio(*sim_ratio(rng, n, n), a)
        return 2 * norm_sf(abs(res.estimate) / res.details["naive_per_event_se"])

    def ols_hc1(rng):
        x = rng.normal(0, 1, 2 * n)
        d = (rng.random(2 * n) < 0.5).astype(float)
        y = 0.5 * x + rng.normal(0, 1, 2 * n) * (0.5 + np.abs(x))  # heteroskedastic
        return regression_test(y, d, x, cov_type="HC1", alpha=a).p_value

    def clus_naive(rng):
        df = sim_clustered(rng, g, m, vc.icc)
        return welch_t(df.loc[df.treatment == 1, "y"], df.loc[df.treatment == 0, "y"], a).p_value

    def clus_cr1(rng):
        df = sim_clustered(rng, g, m, vc.icc)
        return regression_test(df["y"], df["treatment"], clusters=df["cluster"], cov_type="CR1",
                               alpha=a).p_value

    def clus_means(rng):
        df = sim_clustered(rng, g, m, vc.icc)
        return cluster_means_welch(df["y"], df["treatment"], df["cluster"], a).p_value

    def cuped_null(rng):
        return cuped_effect(*sim_with_covariate(rng, n, n, vc.cuped_rho), a).p_value

    def perm(rng):
        t, c = sim_continuous(rng, n, n, dist="lognormal")
        return permutation_test(t, c, 500, int(rng.integers(1 << 30)), a, n_boot=200).p_value

    blocks = [
        ("welch_t", "normal, n=(n/2, n), SD ratio 2 (smaller arm noisier)", welch_uneq, r, True),
        ("student_t", "same data: pooled variance (wrong model)", student_uneq, r, False),
        ("welch_t", "lognormal (heavy right tail)", welch_lognormal, r, True),
        ("two_proportion_z", "p = 0.10", twoprop, r, True),
        ("fisher_exact", "n = 40 per arm, p = 0.05 (sparse cells)", fisher_small, r, True),
        ("chi2_independence", "3 arms x binary, p = 0.2", chi2_3arm, r, True),
        ("mann_whitney_u", "normal", mwu, r, True),
        ("paired_t", "pre/post, rho = 0.6", paired, r, True),
        ("mcnemar", "paired binary, p = 0.3", mcn, r, True),
        ("poisson_exact", "Poisson counts, varying exposure", pois, r, True),
        ("poisson_exact (naive)", "overdispersed counts (NB, k = 1), Poisson SE", pois_overdisp_naive, r,
         False),
        ("quasi_poisson", "overdispersed counts (NB, k = 1), dispersion-corrected", pois_overdisp_quasi, r,
         True),
        ("delta_ratio", "clicks/views per user (user-randomized)", ratio_delta, r, True),
        ("naive per-event z", "same data treating views as independent", ratio_naive, r, False),
        ("ols_hc1", "heteroskedastic errors with a covariate", ols_hc1, r, True),
        ("welch_t (naive)", f"cluster-randomized, {g} clusters x {m}, ICC {vc.icc}", clus_naive, r, False),
        ("ols_cr1", "same data, cluster-robust SEs", clus_cr1, r, True),
        ("cluster_means_welch", "same data, cluster means", clus_means, r, True),
        ("cuped_welch", f"pre-period covariate rho = {vc.cuped_rho}", cuped_null, r, True),
        ("permutation", "lognormal, 500 permutations", perm, vc.permutation_reps, True),
    ]
    out = []
    for i, (name, scen, fn, reps, expect_valid) in enumerate(blocks):
        seed = vc.seed + 1000 * i
        row = {"test": name, "scenario": scen, "seed": seed, "expected_valid": expect_valid,
               **_va_rate(_va_loop(fn, reps, seed, a), reps, a)}
        row["valid_at_level"] = row["rate"] <= a + row["tolerance_3se"]
        out.append(row)
    return out


def power_suite(vc: ValidationConfig) -> list[dict]:
    """Simulated vs analytic power for means (Welch) and proportions (pooled z)."""
    a, reps, d = vc.alpha, vc.power_reps, vc.effect_size_d
    out = []
    for i, n in enumerate([50, 100, 200, 400]):
        seed = vc.seed + 50_000 + i

        def f(rng, n=n):
            return welch_t(*sim_continuous(rng, n, n, effect=d), a).p_value

        out.append({"metric": "continuous", "n_per_arm": n, "effect": d, "seed": seed,
                    "analytic": power_two_means(n, d, 1.0, a), **_va_rate(_va_loop(f, reps, seed, a), reps)})
    for i, n in enumerate([250, 500, 1000, 2000]):
        seed = vc.seed + 60_000 + i

        def f(rng, n=n):
            t, c = sim_binary(rng, n, n, 0.10, 0.03)
            return two_proportion_z(int(t.sum()), n, int(c.sum()), n, a).p_value

        out.append({"metric": "binary", "n_per_arm": n, "effect": 0.03, "seed": seed,
                    "analytic": power_two_proportions(n, 0.10, 0.13, a),
                    **_va_rate(_va_loop(f, reps, seed, a), reps)})
    return out


def cuped_suite(vc: ValidationConfig, reps: int | None = None) -> dict:
    """Measured variance reduction of CUPED vs the theoretical rho^2, plus bias and power gain."""
    reps = reps or max(200, vc.power_reps // 2)
    rng = np.random.default_rng(vc.seed + 70_000)
    n, rho, eff = vc.n_per_arm, vc.cuped_rho, vc.effect_size_d
    raw, adj, vr, rej_raw, rej_adj = [], [], [], 0, 0
    for _ in range(reps):
        yt, xt, yc, xc = sim_with_covariate(rng, n, n, rho, eff)
        res = cuped_effect(yt, xt, yc, xc, vc.alpha)
        raw.append(res.details["unadjusted_estimate"])
        adj.append(res.estimate)
        vr.append(res.details["variance_reduction"])
        rej_adj += int(res.p_value < vc.alpha)
        rej_raw += int(welch_t(yt, yc, vc.alpha).p_value < vc.alpha)
    raw, adj = np.array(raw), np.array(adj)
    return {"reps": reps, "seed": vc.seed + 70_000, "rho": rho, "n_per_arm": n, "true_effect": eff,
            "theory_variance_reduction": rho ** 2,
            "mean_in_sample_variance_reduction": float(np.mean(vr)),
            "estimator_variance_ratio": float(adj.var(ddof=1) / raw.var(ddof=1)),
            "measured_variance_reduction": float(1 - adj.var(ddof=1) / raw.var(ddof=1)),
            "bias_unadjusted": float(raw.mean() - eff), "bias_cuped": float(adj.mean() - eff),
            "bias_cuped_mc_se": float(adj.std(ddof=1) / math.sqrt(reps)),
            "power_unadjusted": _va_rate(rej_raw, reps), "power_cuped": _va_rate(rej_adj, reps)}


def peeking_suite(vc: ValidationConfig) -> list[dict]:
    """Type I error of naive peeking vs fixed horizon vs O'Brien-Fleming alpha spending."""
    out = []
    for i, k in enumerate(vc.peeking_looks):
        res = peeking_simulation(k, vc.n_per_look, vc.peeking_reps, vc.alpha, vc.seed + 80_000 + i)
        out.append({"looks": k, "seed": res["seed"], "reps": res["reps"], "n_per_look": vc.n_per_look,
                    "naive_peeking": res["naive_peeking"], "fixed_horizon": res["fixed_horizon"],
                    "alpha_spending": res["alpha_spending"], "bounds": res["bounds"]})
    return out


def srm_suite(vc: ValidationConfig) -> dict:
    """False-alarm rate of the SRM check on healthy assignment, and detection of a 1% logging loss.

    A loss L in one arm of a 50/50 test gives chi2 ~ N L^2 / 4 (N total), so a 1% loss needs N of order
    one million to be flagged at p < 0.001; the suite measures detection at N = 1,000,000.
    """
    rng = np.random.default_rng(vc.seed + 90_000)
    reps = vc.reps
    fa = sum(srm_check(sim_assignment_counts(rng, 20_000, [0.5, 0.5]), [0.5, 0.5])["srm_detected"]
             for _ in range(reps))
    det = sum(srm_check(sim_assignment_counts(rng, 1_000_000, [0.5, 0.5], (1, 0.01)),
                        [0.5, 0.5])["srm_detected"] for _ in range(reps // 4))
    return {"seed": vc.seed + 90_000, "threshold": 0.001,
            "false_alarm": {"n_total": 20_000, **_va_rate(fa, reps)},
            "detection_1pct_loss": {"n_total": 1_000_000, **_va_rate(det, reps // 4)}}


def missingness_suite(vc: ValidationConfig, reps: int | None = None) -> list[dict]:
    """Bias and CI coverage of complete-case Welch under MCAR vs MNAR missing outcomes."""
    reps = reps or max(200, vc.power_reps // 2)
    out = []
    for i, mech in enumerate(["mcar", "mnar"]):
        rng = np.random.default_rng(vc.seed + 100_000 + i)
        est, cover = [], 0
        for _ in range(reps):
            t, c = sim_continuous(rng, vc.n_per_arm, vc.n_per_arm, effect=vc.effect_size_d)
            t = apply_missingness(rng, t, 0.2, mech)
            c = apply_missingness(rng, c, 0.2, "mcar")
            res = welch_t(t, c, vc.alpha)
            est.append(res.estimate)
            cover += int(res.ci_low <= vc.effect_size_d <= res.ci_high)
        e = np.array(est)
        out.append({"mechanism": f"treatment {mech.upper()}, control MCAR, 20% missing", "reps": reps,
                    "seed": vc.seed + 100_000 + i, "true_effect": vc.effect_size_d,
                    "bias": float(e.mean() - vc.effect_size_d),
                    "bias_mc_se": float(e.std(ddof=1) / math.sqrt(reps)),
                    "ci_coverage": _va_rate(cover, reps)})
    return out


def multiplicity_suite(vc: ValidationConfig, reps: int | None = None, k: int = 10) -> dict:
    """FWER over k correlated null endpoints (none, Bonferroni, Holm) and FDR of BH with 5 true effects."""
    reps = reps or vc.power_reps
    rng = np.random.default_rng(vc.seed + 110_000)
    fw = {"none": 0, "bonferroni": 0, "holm": 0, "bh": 0}
    fdp, power_bh, power_holm = [], [], []
    eff = np.r_[np.full(5, 0.3), np.zeros(k - 5)]
    for _ in range(reps):
        t, c = sim_multiple_endpoints(rng, vc.n_per_arm, k, 0.3)
        p = np.array([welch_t(t[:, j], c[:, j], vc.alpha).p_value for j in range(k)])
        fw["none"] += int((p < vc.alpha).any())
        for meth in ("bonferroni", "holm", "bh"):
            fw[meth] += int((adjust_pvalues(p, meth) < vc.alpha).any())
        t2, c2 = sim_multiple_endpoints(rng, vc.n_per_arm, k, 0.3, eff)
        p2 = np.array([welch_t(t2[:, j], c2[:, j], vc.alpha).p_value for j in range(k)])
        rej = adjust_pvalues(p2, "bh") < vc.alpha
        fdp.append(rej[5:].sum() / max(rej.sum(), 1))
        power_bh.append(rej[:5].mean())
        power_holm.append((adjust_pvalues(p2, "holm") < vc.alpha)[:5].mean())
    return {"k": k, "reps": reps, "seed": vc.seed + 110_000, "endpoint_correlation": 0.3,
            "fwer_all_null": {m: _va_rate(v, reps) for m, v in fw.items()},
            "bh_fdr_5_true_effects": float(np.mean(fdp)),
            "bh_fdr_mc_se": float(np.std(fdp, ddof=1) / math.sqrt(reps)),
            "average_power_bh": float(np.mean(power_bh)), "average_power_holm": float(np.mean(power_holm))}


def validation_id(vc: ValidationConfig, version: str) -> str:
    """Deterministic id from the validation config and package version."""
    h = hashlib.sha256(json.dumps(vc.model_dump(mode="json"), sort_keys=True).encode())
    h.update(version.encode())
    return h.hexdigest()[:12]


def run_validation(vc: ValidationConfig, version: str = "0") -> dict:
    """Run every block; returns a JSON-serialisable dict with seeds, configs and timings."""
    timings, out = {}, {}
    for name, fn in (("type_one_error", type_one_error_suite), ("power", power_suite),
                     ("cuped", cuped_suite), ("peeking", peeking_suite), ("srm", srm_suite),
                     ("missingness", missingness_suite), ("multiplicity", multiplicity_suite)):
        t0 = time.perf_counter()
        out[name] = fn(vc)
        timings[name] = round(time.perf_counter() - t0, 2)
    t1 = out["type_one_error"]
    valid = [x for x in t1 if x["expected_valid"]]
    naive = [x for x in t1 if not x["expected_valid"]]
    return {"validation_id": validation_id(vc, version), "package_version": version,
            "config": vc.model_dump(mode="json"), "timings_s": timings, **out,
            "summary": {"valid_tests_at_level": sum(1 for x in valid if x["valid_at_level"]),
                        "valid_tests_total": len(valid),
                        "naive_analyses_over_rejecting": sum(1 for x in naive if not x["valid_at_level"]),
                        "naive_analyses_total": len(naive)}}
