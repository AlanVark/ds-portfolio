import numpy as np
import pytest

from reliability.survival import (
    concordance_index,
    cox_ph,
    kaplan_meier,
    km_median,
    truncate_to_censor,
    weibull_mle,
)


def test_km_without_censoring_is_one_minus_ecdf():
    t = np.array([3, 5, 5, 8, 10])
    km = kaplan_meier(t, np.ones(5))
    assert np.allclose(km["survival"], [0.8, 0.4, 0.2, 0.0])
    assert km_median(km) == 5


def test_km_handles_censoring_hand_computed():
    # times 2(event) 3(censored) 4(event) 5(event); S(2)=3/4, S(4)=3/4*1/2, S(5)=0
    km = kaplan_meier([2, 3, 4, 5], [1, 0, 1, 1])
    s = dict(zip(km["time"], km["survival"]))
    assert s[2] == pytest.approx(0.75)
    assert s[3] == pytest.approx(0.75)        # censoring does not drop the curve
    assert s[4] == pytest.approx(0.375)
    assert km.loc[km["time"] == 3, "n_censor"].item() == 1


def test_censoring_is_administrative_and_before_failure():
    life = np.arange(100, 200, dtype=float)
    t, e = truncate_to_censor(life, 0.3, seed=1)
    assert 0 < (e == 0).sum() <= 30
    assert np.all(t[e == 0] < life[e == 0]) and np.all(t[e == 1] == life[e == 1])
    assert np.all(truncate_to_censor(life, 0.0, seed=1)[1] == 1)


def test_km_with_censoring_beats_naive_on_known_truth():
    rng = np.random.default_rng(2)
    life = rng.weibull(3.0, 4000) * 200
    t, e = truncate_to_censor(life, 0.8, seed=3)
    assert (e == 0).mean() > 0.25
    true_median = 200 * np.log(2) ** (1 / 3)
    km_med = km_median(kaplan_meier(t, e))
    assert abs(km_med - true_median) < 0.03 * true_median
    assert np.median(t) < 0.95 * true_median   # treating censored as failures is biased low


def test_weibull_mle_recovers_parameters_with_censoring():
    rng = np.random.default_rng(4)
    life = rng.weibull(2.5, 3000) * 150
    t, e = truncate_to_censor(life, 0.6, seed=5)
    fit = weibull_mle(t, e)
    assert fit["shape"] == pytest.approx(2.5, rel=0.06)
    assert fit["scale"] == pytest.approx(150, rel=0.03)
    assert fit["events"] == int(e.sum())


def _cox_data(n=800, seed=6):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    T = rng.exponential(1 / np.exp(X @ np.array([0.7, -0.4])))
    C = rng.exponential(2.0, n)
    return np.minimum(T, C), (T <= C).astype(int), X


def test_cox_newton_recovers_known_log_hazard_ratios():
    t, e, X = _cox_data()
    fit = cox_ph(t, e, X)
    assert np.allclose(fit["beta"], [0.7, -0.4], atol=0.12)
    assert all(s > 0 for s in fit["se"])
    assert fit["lr_stat"] > 50
    assert concordance_index(t, e, X @ np.array(fit["beta"])) > 0.6


def test_cox_matches_lifelines_without_ties():
    t, e, X = _cox_data(300, seed=7)
    ours = cox_ph(t, e, X)
    lifelines = pytest.importorskip("lifelines")
    import pandas as pd

    df = pd.DataFrame({"T": t, "E": e, "x0": X[:, 0], "x1": X[:, 1]})
    ref = lifelines.CoxPHFitter().fit(df, "T", "E")  # Efron == Breslow when there are no ties
    assert np.allclose(ours["beta"], ref.params_.to_numpy(), atol=1e-4)
    assert np.allclose(ours["se"], ref.standard_errors_.to_numpy(), rtol=1e-3)


def test_cox_breslow_ties_match_statsmodels():
    t, e, X = _cox_data(300, seed=8)
    t = np.ceil(t * 5)  # heavy ties
    ours = cox_ph(t, e, X)
    assert np.isfinite(ours["beta"]).all() and ours["lr_stat"] > 0
    sm = pytest.importorskip("statsmodels.api")
    ref = sm.PHReg(t, X, status=e, ties="breslow").fit()
    assert np.allclose(ours["beta"], ref.params, atol=1e-5)


def test_concordance_perfect_ranking():
    assert concordance_index([1, 2, 3, 4], [1, 1, 1, 1], [4, 3, 2, 1]) == 1.0
