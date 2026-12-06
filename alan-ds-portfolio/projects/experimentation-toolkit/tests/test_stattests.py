import math

import numpy as np
import pytest

from exptoolkit.distributions import t_two_sided_p
from exptoolkit.results import DesignError
from exptoolkit.stattests import (
    bootstrap_diff,
    chi2_independence,
    cluster_means_welch,
    delta_ratio,
    fisher_exact,
    mann_whitney_u,
    mcnemar,
    ols_fit,
    paired_t,
    permutation_test,
    poisson_rate_test,
    rank_average,
    regression_test,
    student_t,
    two_proportion_z,
    welch_t,
    yuen_trimmed,
)

A = [1.0, 2.0, 3.0, 4.0, 5.0]
B = [2.0, 4.0, 6.0, 8.0, 10.0]


def test_welch_hand_computed():
    r = welch_t(A, B)
    assert r.estimate == pytest.approx(-3.0)
    assert r.details["se"] == pytest.approx(math.sqrt(2.5))
    assert r.df == pytest.approx(6.25 / 1.0625)
    assert r.statistic == pytest.approx(-3 / math.sqrt(2.5))
    assert r.p_value == pytest.approx(t_two_sided_p(-3 / math.sqrt(2.5), 6.25 / 1.0625))
    assert r.ci_low < r.estimate < r.ci_high
    assert set(r.as_dict()) >= {"test", "estimate", "ci_low", "ci_high", "p_value", "assumptions", "warnings"}


def test_student_pooled_and_unequal_variance_warning():
    r = student_t(A, B)
    assert r.df == 8 and r.details["pooled_sd"] == pytest.approx(2.5)
    x = np.r_[np.zeros(10), np.ones(10) * 50]
    y = np.random.default_rng(0).normal(0, 1, 200)
    r2 = student_t(x, y)
    assert not r2.assumptions["equal_variances"]["passed"]
    assert any("welch" in w.lower() for w in r2.warnings)


def test_missing_outcomes_are_dropped_with_warning():
    r = welch_t([1.0, np.nan, 3.0, 4.0], [2.0, 2.5, np.nan, 3.0, 1.0])
    assert r.n == {"treatment": 3, "control": 4}
    assert sum("missing" in w for w in r.warnings) == 2
    with pytest.raises(ValueError, match="at least 2"):
        welch_t([np.nan, 1.0], [1.0, 2.0])


def test_skewed_small_sample_triggers_normality_warning(rng):
    x = rng.lognormal(0, 2, 30)
    r = welch_t(x, rng.lognormal(0, 2, 30))
    assert any("Cochran" in w for w in r.warnings)


def test_paired_t_refuses_unpaired_and_beats_welch_on_correlated_pairs(rng):
    with pytest.raises(DesignError, match="unpaired"):
        paired_t([1, 2, 3], [1, 2])
    with pytest.raises(DesignError, match="duplicate"):
        paired_t([1, 2, 3], [1, 2, 3], ids_treatment=["a", "a", "b"], ids_control=["a", "b", "c"])
    base = rng.normal(0, 3, 60)
    after, before = base + 0.5 + rng.normal(0, 0.5, 60), base + rng.normal(0, 0.5, 60)
    rp, rw = paired_t(after, before), welch_t(after, before)
    assert rp.estimate == pytest.approx(rw.estimate)
    assert rp.p_value < rw.p_value and rp.details["within_pair_correlation"] > 0.9


def test_paired_t_aligns_by_ids_and_drops_incomplete_pairs():
    r = paired_t([5.0, 7.0, 9.0, np.nan], [4.0, 6.0, 7.0, 1.0], ids_treatment=["a", "b", "c", "d"],
                 ids_control=["c", "a", "b", "d"])
    # aligned: a 5-6, b 7-7, c 9-4 ; d dropped (missing)
    assert r.n == {"pairs": 3}
    assert r.estimate == pytest.approx(((5 - 6) + (7 - 7) + (9 - 4)) / 3)
    assert any("missing" in w for w in r.warnings)


def test_two_proportion_z_hand_value_and_chi2_identity():
    r = two_proportion_z(60, 500, 40, 500)
    assert r.statistic == pytest.approx(0.04 / math.sqrt(0.09 * 2 / 500))
    chi = chi2_independence([[60, 440], [40, 460]])
    assert chi.statistic == pytest.approx(r.statistic ** 2)
    assert chi.p_value == pytest.approx(r.p_value, rel=1e-9)
    assert r.details["relative_lift"] == pytest.approx(0.5)
    unpooled = two_proportion_z(60, 500, 40, 500, pooled=False)
    assert unpooled.statistic == pytest.approx(0.04 / r.details["se_ci"])


def test_sparse_cells_warn_and_fisher_exact_tea_tasting():
    r = two_proportion_z(2, 20, 0, 20)
    assert not r.assumptions["expected_cells_ge_5"]["passed"]
    assert any("fisher_exact" in w for w in r.warnings)
    f = fisher_exact([[3, 1], [1, 3]])
    assert f.p_value == pytest.approx(34 / 70, abs=1e-12)
    assert fisher_exact([[0, 10], [0, 10]]).p_value == pytest.approx(1.0)
    chi = chi2_independence([[3, 1], [1, 3]])
    assert not chi.assumptions["cochran_expected_counts"]["passed"]


def test_mcnemar_exact_and_continuity_corrected():
    t = [[30, 10], [2, 40]]
    r = mcnemar(t)  # 12 discordant pairs -> exact
    assert r.test == "mcnemar_exact"
    assert r.p_value == pytest.approx(158 / 4096, abs=1e-12)
    assert r.details["chi2_cc"] == pytest.approx(49 / 12)
    assert r.estimate == pytest.approx(8 / 82)
    big = mcnemar([[100, 40], [15, 100]])
    assert big.test == "mcnemar_cc"


def test_rank_average_and_mann_whitney_with_ties():
    ranks, ties = rank_average([2, 1, 2, 3, 2])
    assert ranks.tolist() == [3.0, 1.0, 3.0, 5.0, 3.0] and sorted(ties.tolist()) == [1, 1, 3]
    r = mann_whitney_u([1, 2, 2], [2, 3, 4])
    assert r.details["U_treatment"] == pytest.approx(1.0)
    var = 9 / 12 * (7 - 24 / 30)
    assert abs(r.statistic) == pytest.approx((3.5 - 0.5) / math.sqrt(var))
    assert mann_whitney_u([1, 2, 3], [4, 5, 6]).estimate == pytest.approx(-1.0)
    x, y = np.arange(20.0), np.arange(5.0, 25.0)
    assert mann_whitney_u(x, y).estimate == pytest.approx(-mann_whitney_u(y, x).estimate)


def test_mann_whitney_flags_zero_inflation(rng):
    x = np.where(rng.random(400) < 0.9, 0.0, rng.exponential(10, 400))
    y = np.where(rng.random(400) < 0.9, 0.0, rng.exponential(10, 400))
    assert any("tied" in w for w in mann_whitney_u(x, y).warnings)


def test_bootstrap_and_permutation_are_seeded_and_sensible(rng):
    t, c = rng.normal(1.0, 1, 80), rng.normal(0, 1, 80)
    b1, b2 = bootstrap_diff(t, c, n_boot=500, seed=3), bootstrap_diff(t, c, n_boot=500, seed=3)
    assert b1.ci_low == b2.ci_low and b1.ci_low < b1.estimate < b1.ci_high
    p = permutation_test(t, c, n_perm=999, seed=1, n_boot=200)
    assert p.p_value == pytest.approx(1 / 1000)  # nothing as extreme as a 1-SD shift at n=80
    same = permutation_test(c, rng.normal(0, 1, 80), n_perm=499, seed=2, n_boot=200)
    assert same.p_value > 0.01


def test_yuen_trimmed_and_degenerate_zero_inflated(rng):
    t, c = rng.standard_t(3, 100) + 0.5, rng.standard_t(3, 100)
    y = yuen_trimmed(t, c, 0.2)
    assert y.p_value is not None and y.ci_low < y.estimate < y.ci_high
    z = np.zeros(1000)
    z[:20] = 50.0
    d = yuen_trimmed(z, z[::-1].copy() * 2, 0.1)
    assert d.p_value is None and any("degenerate" in w for w in d.warnings)


def test_ols_classical_equals_student_and_cr1_singletons_equal_hc1(rng):
    y = np.r_[A, B]
    d = np.r_[np.ones(5), np.zeros(5)]
    r = regression_test(y, d, cov_type="classical")
    s = student_t(A, B)
    assert r.estimate == pytest.approx(s.estimate)
    assert (r.ci_high - r.ci_low) == pytest.approx(s.ci_high - s.ci_low)
    x = np.column_stack([np.ones(50), rng.normal(size=50), rng.normal(size=50)])
    yy = x @ np.array([1.0, 2.0, -1.0]) + rng.normal(size=50) * (1 + np.abs(x[:, 1]))
    hc1 = ols_fit(yy, x, "HC1")
    cr1 = ols_fit(yy, x, "CR1", clusters=np.arange(50))
    assert np.allclose(cr1["se"], hc1["se"], rtol=1e-10, atol=0)
    with pytest.raises(ValueError, match="rank deficient"):
        ols_fit(yy, np.column_stack([x, x[:, 1] * 2]), "HC1")


def test_cluster_robust_se_larger_than_naive_on_clustered_data(rng):
    g = np.repeat(np.arange(30), 20)
    d = (np.arange(30) % 2)[g].astype(float)
    y = rng.normal(0, 1, 30)[g] + rng.normal(0, 1, g.size)
    naive = regression_test(y, d, cov_type="HC1")
    cr1 = regression_test(y, d, clusters=g, cov_type="CR1")
    assert (cr1.ci_high - cr1.ci_low) > 2 * (naive.ci_high - naive.ci_low)
    assert cr1.df == 29
    cm = cluster_means_welch(y, d, g)
    assert cm.n == {"treatment": 15, "control": 15}
    with pytest.raises(DesignError):
        cluster_means_welch(y, (rng.random(g.size) < 0.5).astype(float), g)


def test_poisson_exact_and_overdispersion(rng):
    r = poisson_rate_test([10], [2])
    assert r.test == "poisson_exact_conditional"
    assert r.p_value == pytest.approx(158 / 4096, abs=1e-12)
    assert r.estimate == pytest.approx(5.0)
    lam = rng.gamma(0.5, 4.0, 400)
    xt, xc = rng.poisson(lam[:200]), rng.poisson(lam[200:])
    od = poisson_rate_test(xt, xc)
    assert od.test == "quasi_poisson_wald" and od.details["dispersion_phi"] > 1.5
    assert any("overdispersed" in w for w in od.warnings)
    z = poisson_rate_test([0, 0, 0], [1, 2, 0])
    assert any("zero events" in w for w in z.warnings)


def test_delta_method_reduces_to_welch_with_constant_denominator(rng):
    t, c = rng.normal(1, 2, 300), rng.normal(0, 1, 300)
    d = delta_ratio(t, np.ones(300), c, np.ones(300))
    w = welch_t(t, c)
    assert d.estimate == pytest.approx(w.estimate)
    assert d.details["se"] == pytest.approx(w.details["se"], rel=1e-12)
    with pytest.raises(ValueError, match="lengths"):
        delta_ratio([1, 2], [1], [1, 2], [1, 2])
