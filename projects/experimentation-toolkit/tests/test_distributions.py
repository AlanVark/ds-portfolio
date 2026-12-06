import math

import numpy as np
import pytest

from exptoolkit.distributions import (
    betainc,
    binom_cdf,
    chi2_cdf,
    chi2_sf,
    f_cdf,
    gammainc_p,
    gammainc_q,
    norm_cdf,
    norm_ppf,
    norm_sf,
    t_cdf,
    t_ppf,
    t_two_sided_p,
)

# Well-known table values (normal, Student t, chi-square and F critical values).
NORMAL_QUANTILES = [(0.975, 1.959963984540054), (0.95, 1.6448536269514722), (0.995, 2.5758293035489004),
                    (0.5, 0.0), (0.025, -1.959963984540054)]
T_QUANTILES = [(0.975, 1, 12.706204736174698), (0.975, 10, 2.2281388519649385),
               (0.975, 30, 2.0422724563012373), (0.95, 5, 2.015048372669157),
               (0.995, 20, 2.8453397097861), (0.975, 2, 4.302652729911275)]
CHI2_CRIT = [(3.841458820694124, 1, 0.95), (5.991464547107979, 2, 0.95), (7.814727903251178, 3, 0.95),
             (18.307038053275146, 10, 0.95), (6.6348966010212145, 1, 0.99)]
F_CRIT = [(3.3258345304130112, 5, 10, 0.95), (3.492828476735632, 2, 20, 0.95)]


@pytest.mark.parametrize("p,z", NORMAL_QUANTILES)
def test_normal_quantiles_match_tables(p, z):
    assert norm_ppf(p) == pytest.approx(z, abs=1e-12)
    assert norm_cdf(z) == pytest.approx(p, abs=1e-14)


def test_normal_tails_are_accurate_far_out():
    assert norm_sf(8.0) == pytest.approx(6.22096057427178e-16, rel=1e-10)
    assert norm_ppf(1e-10) == pytest.approx(-6.361340902404056, rel=1e-10)
    assert norm_cdf(1.96) == pytest.approx(0.9750021048517795, abs=1e-15)


@pytest.mark.parametrize("p,df,t", T_QUANTILES)
def test_t_quantiles_match_tables(p, df, t):
    assert t_ppf(p, df) == pytest.approx(t, rel=1e-9)
    assert t_cdf(t, df) == pytest.approx(p, abs=1e-12)


def test_t_closed_forms_and_limits():
    assert t_cdf(1.0, 1) == pytest.approx(0.75, abs=1e-14)          # Cauchy
    for x in (-3.0, -0.5, 0.0, 0.7, 4.0):                           # df = 2 closed form
        assert t_cdf(x, 2) == pytest.approx(0.5 + x / (2 * math.sqrt(2 + x * x)), abs=1e-13)
    assert t_ppf(0.975, 1e8) == pytest.approx(1.959963984540054, rel=1e-9)
    assert t_two_sided_p(2.0, 40000) == pytest.approx(2 * norm_sf(2.0), rel=2e-4)  # large df -> normal
    assert t_ppf(0.025, 7) == pytest.approx(-t_ppf(0.975, 7), rel=1e-12)


@pytest.mark.parametrize("x,k,p", CHI2_CRIT)
def test_chi2_critical_values(x, k, p):
    assert chi2_cdf(x, k) == pytest.approx(p, abs=1e-10)
    assert chi2_sf(x, k) == pytest.approx(1 - p, abs=1e-10)


def test_chi2_df2_is_exponential_and_tail_is_precise():
    for x in (0.1, 1.0, 5.0, 30.0):
        assert chi2_cdf(x, 2) == pytest.approx(1 - math.exp(-x / 2), abs=1e-14)
    assert chi2_sf(100.0, 2) == pytest.approx(math.exp(-50.0), rel=1e-10)


@pytest.mark.parametrize("x,d1,d2,p", F_CRIT)
def test_f_critical_values(x, d1, d2, p):
    assert f_cdf(x, d1, d2) == pytest.approx(p, abs=1e-8)


def test_f_identities():
    t = t_ppf(0.975, 10)
    assert f_cdf(t * t, 1, 10) == pytest.approx(0.95, abs=1e-10)      # F(1, v) = t_v^2
    assert f_cdf(1.0, 7, 7) == pytest.approx(0.5, abs=1e-12)           # symmetry
    assert f_cdf(1.3, 2, 9) == pytest.approx(1 - (1 + 2 * 1.3 / 9) ** (-4.5), abs=1e-12)


def test_incomplete_beta_and_gamma_identities():
    assert betainc(2.0, 3.0, 0.4) == pytest.approx(0.5248, abs=1e-12)  # closed form for integer a, b
    assert betainc(1.0, 1.0, 0.37) == pytest.approx(0.37, abs=1e-14)
    assert gammainc_p(1.0, 2.0) == pytest.approx(1 - math.exp(-2.0), abs=1e-14)
    assert gammainc_p(3.5, 2.2) + gammainc_q(3.5, 2.2) == pytest.approx(1.0, abs=1e-14)


def test_binomial_cdf_matches_direct_sum():
    n, p = 12, 0.3
    for k in range(-1, 13):
        direct = sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))
        assert binom_cdf(k, n, p) == pytest.approx(direct, abs=1e-13)


def test_vectorised_inputs_return_arrays():
    out = t_cdf(np.array([-1.0, 0.0, 1.0]), 5)
    assert isinstance(out, np.ndarray) and out.shape == (3,)
    assert out[1] == pytest.approx(0.5)
    assert isinstance(norm_cdf(0.3), float)


def test_against_scipy_on_a_grid():
    stats = pytest.importorskip("scipy.stats")
    special = pytest.importorskip("scipy.special")
    xs = np.linspace(-6, 6, 25)
    for df in (1, 2.5, 7, 30, 500):
        assert np.allclose(t_cdf(xs, df), stats.t.cdf(xs, df), rtol=1e-10, atol=1e-14)
    ps = np.linspace(0.001, 0.999, 31)
    for df in (1, 3, 12, 100):
        assert np.allclose(t_ppf(ps, df), stats.t.ppf(ps, df), rtol=1e-9, atol=0)
    assert np.allclose(norm_ppf(ps), stats.norm.ppf(ps), rtol=1e-12, atol=0)
    xg = np.linspace(0.01, 60, 40)
    for k in (1, 2, 5, 17, 80):
        assert np.allclose(chi2_sf(xg, k), stats.chi2.sf(xg, k), rtol=1e-9, atol=1e-300)
    for d1, d2 in ((1, 5), (4, 12), (30, 3)):
        assert np.allclose(f_cdf(xg / 10, d1, d2), stats.f.cdf(xg / 10, d1, d2), rtol=1e-9, atol=0)
    a = np.array([0.5, 2.0, 30.0, 400.0])
    assert np.allclose(betainc(a, 3.0, 0.3), special.betainc(a, 3.0, 0.3), rtol=1e-9, atol=1e-300)
    assert np.allclose(gammainc_p(a, 20.0), special.gammainc(a, 20.0), rtol=1e-9, atol=1e-300)