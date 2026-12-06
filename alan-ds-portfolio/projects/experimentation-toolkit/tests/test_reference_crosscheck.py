"""Optional cross-checks against scipy / statsmodels (installed by the `dev` extra in CI)."""
import numpy as np
import pytest

from exptoolkit.stattests import (
    chi2_independence,
    fisher_exact,
    mann_whitney_u,
    mcnemar,
    ols_fit,
    student_t,
    welch_t,
)


def test_two_sample_tests_match_scipy(rng):
    stats = pytest.importorskip("scipy.stats")
    a, b = rng.lognormal(0, 1, 70), rng.lognormal(0.2, 1.3, 55)
    assert welch_t(a, b).p_value == pytest.approx(stats.ttest_ind(a, b, equal_var=False).pvalue, rel=1e-8)
    assert student_t(a, b).p_value == pytest.approx(stats.ttest_ind(a, b).pvalue, rel=1e-8)
    ar, br = np.round(a, 1), np.round(b, 1)  # create ties
    ref = stats.mannwhitneyu(ar, br, alternative="two-sided", method="asymptotic", use_continuity=True)
    mw = mann_whitney_u(ar, br)
    assert mw.p_value == pytest.approx(ref.pvalue, rel=1e-8)
    assert mw.details["U_treatment"] == pytest.approx(ref.statistic)


def test_table_tests_match_scipy():
    stats = pytest.importorskip("scipy.stats")
    t = [[7, 12], [1, 9]]
    assert fisher_exact(t).p_value == pytest.approx(stats.fisher_exact(t).pvalue, rel=1e-9)
    big = [[30, 45, 20], [25, 50, 40]]
    ref = stats.chi2_contingency(big, correction=False)
    assert chi2_independence(big).p_value == pytest.approx(ref.pvalue, rel=1e-9)


def test_mcnemar_and_ols_match_statsmodels(rng):
    sm = pytest.importorskip("statsmodels.api")
    ct = pytest.importorskip("statsmodels.stats.contingency_tables")
    tab = [[20, 9], [3, 30]]
    assert mcnemar(tab, method="exact").p_value == pytest.approx(ct.mcnemar(tab, exact=True).pvalue, rel=1e-9)
    x = sm.add_constant(rng.normal(size=(120, 2)))
    g = np.repeat(np.arange(30), 4)
    y = x @ [1.0, 0.5, -0.3] + rng.normal(size=30)[g] + rng.normal(size=120)
    hc1 = sm.OLS(y, x).fit(cov_type="HC1")
    cr = sm.OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": g})
    assert np.allclose(ols_fit(y, x, "HC1")["se"], hc1.bse, rtol=1e-8, atol=0)
    assert np.allclose(ols_fit(y, x, "CR1", g)["se"], cr.bse, rtol=1e-8, atol=0)