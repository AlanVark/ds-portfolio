import numpy as np
import pytest

from exptoolkit.design import (
    adjust_pvalues,
    benjamini_hochberg,
    bonferroni,
    cuped_effect,
    cuped_theta,
    design_effect,
    holm,
    icc_oneway,
    mde_two_means,
    mde_two_proportions,
    power_two_means,
    power_two_proportions,
    sample_size_two_means,
    sample_size_two_proportions,
    simulated_power,
    srm_check,
)
from exptoolkit.simulate import sim_clustered, sim_continuous, sim_with_covariate
from exptoolkit.stattests import welch_t


def test_sample_size_means_textbook_value():
    assert sample_size_two_means(0.5, 1.0) == 63           # d = 0.5, alpha 0.05, power 0.8 (normal approx)
    assert power_two_means(63, 0.5, 1.0) >= 0.8 > power_two_means(62, 0.5, 1.0)
    assert mde_two_means(63, 1.0) == pytest.approx(0.5, rel=0.01)


def test_sample_size_proportions_textbook_value():
    n = sample_size_two_proportions(0.10, 0.02)
    assert n == 3841                                        # 10% vs 12%, classic reference figure
    assert power_two_proportions(n, 0.10, 0.12) == pytest.approx(0.80, abs=0.005)
    assert mde_two_proportions(n, 0.10) == pytest.approx(0.02, abs=2e-4)
    with pytest.raises(ValueError):
        sample_size_two_proportions(0.99, 0.02)


def test_simulated_power_matches_analytic():
    gen = lambda rng: sim_continuous(rng, 100, 100, effect=0.4)  # noqa: E731
    res = simulated_power(gen, welch_t, reps=400, seed=11)
    analytic = power_two_means(100, 0.4, 1.0)
    assert abs(res["rate"] - analytic) < 4 * res["mc_se"] + 0.01


def test_design_effect_and_icc_recovery(rng):
    assert design_effect(25, 0.05) == pytest.approx(2.2)
    assert design_effect(1, 0.3) == pytest.approx(1.0)
    df = sim_clustered(rng, 300, 20, 0.10)
    assert icc_oneway(df["y"], df["cluster"]) == pytest.approx(0.10, abs=0.03)


def test_cuped_variance_reduction_close_to_rho_squared(rng):
    yt, xt, yc, xc = sim_with_covariate(rng, 5000, 5000, 0.6, effect=0.1)
    r = cuped_effect(yt, xt, yc, xc)
    assert r.details["variance_reduction"] == pytest.approx(0.36, abs=0.03)
    assert r.details["se_ratio"] == pytest.approx(0.8, abs=0.03)
    assert r.ci_low < 0.1 < r.ci_high
    assert cuped_theta(np.r_[yt, yc], np.r_[xt, xc]) == pytest.approx(0.6, abs=0.03)
    with pytest.raises(ValueError, match="before treatment"):
        cuped_effect(yt, xt, yc, xc, covariate_is_pre_treatment=False)


def test_srm_detection():
    ok = srm_check([10_020, 9_980], [0.5, 0.5])
    assert not ok["srm_detected"] and ok["p_value"] > 0.5
    bad = srm_check([10_000, 9_500], [0.5, 0.5])
    assert bad["srm_detected"] and bad["p_value"] < 1e-3
    with pytest.raises(ValueError):
        srm_check([1, 2, 3], [0.5, 0.5])


def test_multiplicity_adjustments_hand_values():
    p = [0.01, 0.04, 0.03, 0.005]
    assert np.allclose(bonferroni(p), [0.04, 0.16, 0.12, 0.02], atol=0)
    assert np.allclose(holm(p), [0.03, 0.06, 0.06, 0.02], atol=0)
    assert np.allclose(benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02], atol=0)
    assert (holm(p) <= bonferroni(p)).all() and (benjamini_hochberg(p) <= holm(p)).all()
    with pytest.raises(ValueError):
        adjust_pvalues(p, "sidak")


def test_multiplicity_against_statsmodels():
    sm = pytest.importorskip("statsmodels.stats.multitest")
    p = np.random.default_rng(0).uniform(0, 0.2, 12)
    assert np.allclose(holm(p), sm.multipletests(p, method="holm")[1], atol=0)
    assert np.allclose(benjamini_hochberg(p), sm.multipletests(p, method="fdr_bh")[1], atol=0)