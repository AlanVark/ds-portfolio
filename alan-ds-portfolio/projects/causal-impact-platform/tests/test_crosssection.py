import numpy as np
import pandas as pd
import pytest

from causal_impact.contracts import DataContractError
from causal_impact.crosssection import (
    att_core,
    cross_sectional_estimates,
    effective_sample_size,
    logistic_irls,
    ols_cluster,
    sigmoid,
    station_dataset,
)
from causal_impact.simulate import simulate_panel


def _logit_data(n=20000, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    X = np.column_stack([np.ones(n), x])
    beta = np.array([-0.5, 1.0, -2.0])
    d = rng.binomial(1, sigmoid(X @ beta))
    return X, d, beta


def test_logistic_irls_recovers_coefficients():
    X, d, beta = _logit_data()
    fit = logistic_irls(X, d, ridge=0.0)
    assert fit["converged"]
    assert np.allclose(fit["beta"], beta, atol=0.08)


def test_logistic_irls_matches_sklearn():
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression

    X, d, _ = _logit_data(4000)
    ours = logistic_irls(X, d, ridge=0.0)["beta"]
    ref = LogisticRegression(penalty=None, max_iter=1000, tol=1e-10).fit(X[:, 1:], d)
    assert np.allclose(ours, np.r_[ref.intercept_, ref.coef_.ravel()], atol=1e-4)


def test_logistic_irls_survives_perfect_separation():
    X = np.column_stack([np.ones(20), np.r_[np.zeros(10), np.ones(10)]])
    d = np.r_[np.zeros(10), np.ones(10)]
    fit = logistic_irls(X, d, ridge=1e-3)
    assert np.all(np.isfinite(fit["beta"]))


def _cluster_data(seed=5):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(30), 8)
    shock = rng.normal(size=30)[g]
    x = rng.normal(size=g.size) + shock
    y = 1 + 0.5 * x + shock + rng.normal(size=g.size)
    return np.column_stack([np.ones(g.size), x]), y, g


def test_cr1_matches_hand_computed_sandwich():
    X, y, g = _cluster_data()
    fit = ols_cluster(X, y, g)
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    u = y - X @ beta
    bread = np.linalg.inv(X.T @ X)
    meat = sum(np.outer(X[g == c].T @ u[g == c], X[g == c].T @ u[g == c]) for c in np.unique(g))
    n, k, G = len(y), X.shape[1], 30
    V = G / (G - 1) * (n - 1) / (n - k) * bread @ meat @ bread
    assert np.allclose(fit["beta"], beta)
    assert np.allclose(fit["cov"], V)


def test_cr1_with_singleton_clusters_is_hc1():
    X, y, _ = _cluster_data()
    fit = ols_cluster(X, y, np.arange(len(y)))
    u = fit["resid"]
    bread = np.linalg.inv(X.T @ X)
    n, k = X.shape
    hc1 = n / (n - k) * bread @ (X.T * u ** 2) @ X @ bread
    assert np.allclose(fit["cov"], hc1)


def test_cr1_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    X, y, g = _cluster_data()
    ref = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": g})
    assert np.allclose(ols_cluster(X, y, g)["se"], ref.bse, rtol=1e-6)


def test_effective_sample_size_bounds():
    assert effective_sample_size(np.ones(50)) == pytest.approx(50)
    assert effective_sample_size(np.r_[1000.0, np.full(49, 1e-6)]) == pytest.approx(1, rel=1e-3)


@pytest.mark.parametrize("wrong", ["propensity", "outcome"])
def test_aipw_is_doubly_robust(wrong):
    rng = np.random.default_rng(11)
    n = 20000
    x = rng.normal(size=n)
    if wrong == "propensity":      # logit linear in x is wrong; outcome model (linear) is right
        d = rng.binomial(1, sigmoid(-1 + 1.2 * x ** 2 - 0.5 * x))
        y0 = 1 + 2 * x
    else:                          # propensity right; outcome model (linear in x) is wrong
        d = rng.binomial(1, sigmoid(0.8 * x))
        y0 = 1 + np.exp(x)
    y = y0 + 0.5 * d + rng.normal(0, 0.5, n)
    r = att_core(x[:, None], y, d, trim=(0.0, 1.0), ridge=0.0)
    assert abs(r["aipw"] - 0.5) < 0.06
    assert abs(r["naive"] - 0.5) > 0.2   # confounding is real in both designs


def test_station_estimators_recover_truth_and_beat_naive(make_cfg):
    cfg = make_cfg()
    cs = cross_sectional_estimates(simulate_panel(cfg.simulation), cfg, n_boot=99)
    t, tt = cs["true_value"], cs["true_value_trimmed"]
    for k, truth in (("regression", t), ("ipw", tt), ("aipw", tt)):
        assert abs(cs[k]["estimate"] - truth) < 3 * cs[k]["se"], k
        assert cs[k]["ci_low"] < cs[k]["ci_high"]
    naive_err = abs(cs["naive_difference"]["estimate"] - t)
    assert naive_err > 2 * abs(cs["aipw"]["estimate"] - tt)


def test_station_week_cr1_point_equals_station_level_ols_on_balanced_panel(make_cfg):
    cfg = make_cfg()
    cs = cross_sectional_estimates(simulate_panel(cfg.simulation), cfg, bootstrap=False)
    reg = cs["regression"]
    assert reg["estimate"] == pytest.approx(reg["station_level_estimate"], abs=1e-10)
    assert reg["n_clusters"] == cs["n_stations"]


def test_weighting_improves_balance(make_cfg):
    cfg = make_cfg()
    cs = cross_sectional_estimates(simulate_panel(cfg.simulation), cfg, bootstrap=False)
    before = max(abs(b["smd_before"]) for b in cs["balance"])
    after = max(abs(b["smd_after"]) for b in cs["balance"])
    assert before > 0.5
    assert after < before / 2


def test_overlap_summary_is_consistent(make_cfg):
    cfg = make_cfg()
    ov = cross_sectional_estimates(simulate_panel(cfg.simulation), cfg, bootstrap=False)["overlap"]
    assert sum(ov["hist_treated"]) == ov["n_treated"]
    assert sum(ov["hist_control"]) == ov["n_control"]
    assert 0 < ov["ess_control_weighted"] <= ov["n_control"] - ov["n_trimmed_control"] + 1e-9


def test_station_features_use_pre_period_only(make_cfg):
    cfg = make_cfg()
    df = simulate_panel(cfg.simulation)
    a = station_dataset(df, cfg.data, cfg.cross_section)
    tampered = df.copy()
    post = tampered.week >= tampered.treatment_start.min()
    tampered.loc[post, "labor_hours"] *= 100
    tampered.loc[post, "eligible_units"] *= 3
    b = station_dataset(tampered, cfg.data, cfg.cross_section)
    feats = a["features"]
    assert np.allclose(a["frame"][feats].to_numpy(), b["frame"][feats].to_numpy())
    assert not {"y_post", "d", "true_post", "true_effect", "cost_per_unit"} & set(feats)


def test_post_window_must_start_after_last_adoption(make_cfg):
    cfg = make_cfg()
    bad = cfg.cross_section.model_copy(update={"post_start": 40})
    with pytest.raises(DataContractError, match="post_start"):
        station_dataset(simulate_panel(cfg.simulation), cfg.data, bad)


def test_station_dataset_needs_both_arms(make_cfg):
    cfg = make_cfg()
    df = simulate_panel(cfg.simulation)
    df = df.assign(treatment_start=pd.Series(np.nan, index=df.index))
    df.loc[df.station_id == "ST0000", "treatment_start"] = 54.0
    df = df[df.station_id.isin(["ST0000"])]
    with pytest.raises(DataContractError):
        station_dataset(df, cfg.data, cfg.cross_section)
