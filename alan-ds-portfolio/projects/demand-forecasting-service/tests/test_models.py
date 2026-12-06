import numpy as np
import pytest

from demand_forecast.gbm import gbm_fit, gbm_predict
from demand_forecast.models import (
    dynreg_design,
    dynreg_fit,
    dynreg_forecast,
    ets_filter,
    ets_fit,
    ets_forecast,
    nelder_mead,
    seasonal_naive_forecast,
)

WEEK = np.array([-8.0, -10.0, -9.0, -4.0, 6.0, 15.0, 10.0])


def _seasonal(n, level=100.0, slope=0.0, sd=2.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return level + slope * t + WEEK[t % 7] + rng.normal(0, sd, n)


def test_nelder_mead_finds_rosenbrock_minimum():
    def f(x):
        return (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2

    x, fx = nelder_mead(f, np.array([-1.2, 1.0]), step=0.5, max_iter=2000, tol=1e-14)
    assert np.allclose(x, [1.0, 1.0], atol=1e-3)
    assert fx < 1e-6


def test_seasonal_naive_repeats_last_week():
    y = np.arange(21, dtype=float)
    assert np.allclose(seasonal_naive_forecast(y, 10, 7), [14, 15, 16, 17, 18, 19, 20, 14, 15, 16])


def test_ets_recovers_weekly_pattern_and_beats_naive():
    y = _seasonal(400, sd=2.0)
    train, test = y[:372], y[372:]
    st = ets_fit(train, 7, 250)
    f = ets_forecast(st, 28)
    truth = 100 + WEEK[np.arange(372, 400) % 7]
    assert np.mean(np.abs(f - truth)) < 1.5
    assert np.mean(np.abs(f - test)) < np.mean(np.abs(seasonal_naive_forecast(train, 28) - test))


def test_ets_damped_trend_flattens_and_fit_minimises_sse():
    y = _seasonal(300, slope=0.3, sd=1.0, seed=3)
    st = ets_fit(y, 7, 300)
    f = ets_forecast(st, 56)
    weekly = f.reshape(8, 7).mean(axis=1)
    steps = np.diff(weekly)
    assert (steps > 0).all() and steps[-1] < steps[0]  # damped: increments shrink
    a, b, g, phi = st["params"]
    assert 0.8 <= phi <= 0.98
    sse_fit = ets_filter(y.tolist(), 7, a, b, g, phi)[0]
    sse_alt = ets_filter(y.tolist(), 7, 0.5, 0.2, 0.2, 0.9)[0]
    assert sse_fit <= sse_alt


def _design(n, events=("SuperBowl",)):
    t = np.arange(n)
    names = np.where(t % 90 == 45, "SuperBowl", "")
    zeros = np.zeros(n)
    return dynreg_design(t % 7, (t % 365) + 1, names, zeros, zeros, np.full(n, 60), zeros, np.ones(n), zeros,
                         t, list(events), 3, 2)


def test_dynamic_regression_recovers_known_coefficients():
    n = 730
    X = _design(n)
    rng = np.random.default_rng(4)
    beta = rng.normal(0, 5, X.shape[1])
    beta[0] = 100
    beta[-6:] = 0  # eve/season/SNAP/price/promo columns are all zero in this design
    y = X @ beta + rng.normal(0, 1, n)
    st = dynreg_fit(y, X, ar_order=0, ridge=1e-8)
    assert np.allclose(st["beta"][:12], beta[:12], atol=0.3)  # intercept, trend, Fourier terms
    assert abs(st["beta"][12] - beta[12]) < 1.5  # event dummy: only ~8 occurrences


def test_dynamic_regression_ar_errors_help_short_horizons():
    n = 760
    X = _design(n)
    rng = np.random.default_rng(5)
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.8 * e[i - 1] + rng.normal(0, 2)
    y = 100 + X[:, 2] * 8 + e
    with_ar = dynreg_fit(y[:732], X[:732], ar_order=7, ridge=1e-8)
    no_ar = dynreg_fit(y[:732], X[:732], ar_order=0, ridge=1e-8)
    h = slice(732, 735)
    err_ar = np.abs(dynreg_forecast(with_ar, X[h]) - y[h]).mean()
    err_no = np.abs(dynreg_forecast(no_ar, X[h]) - y[h]).mean()
    assert err_ar <= err_no + 0.5


def test_gbm_learns_step_and_interaction_and_is_deterministic():
    rng = np.random.default_rng(6)
    X = rng.uniform(0, 1, size=(4000, 4))
    y = 3 * (X[:, 0] > 0.5) + 2 * (X[:, 1] > 0.3) * (X[:, 2] > 0.6) + rng.normal(0, 0.1, 4000)
    m1 = gbm_fit(X[:3000], y[:3000], n_trees=150, max_depth=3, learning_rate=0.1, min_leaf=20, seed=1)
    m2 = gbm_fit(X[:3000], y[:3000], n_trees=150, max_depth=3, learning_rate=0.1, min_leaf=20, seed=1)
    p = gbm_predict(m1, X[3000:])
    assert np.array_equal(p, gbm_predict(m2, X[3000:]))
    mse = np.mean((p - y[3000:]) ** 2)
    assert mse < 0.05 * np.var(y[3000:])


# ---------------------------------------------------------------- optional cross-checks (run in CI)
def test_cross_check_ets_against_statsmodels():
    pytest.importorskip("statsmodels")
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = _seasonal(400, slope=0.05, sd=2.0, seed=7)
    ours = ets_forecast(ets_fit(y[:372], 7, 300), 28)
    ref = ExponentialSmoothing(y[:372], trend="add", damped_trend=True, seasonal="add",
                               seasonal_periods=7).fit().forecast(28)
    mae_ours, mae_ref = np.abs(ours - y[372:]).mean(), np.abs(ref - y[372:]).mean()
    assert mae_ours <= 1.25 * mae_ref + 0.5


def test_cross_check_dynamic_regression_against_sarimax():
    pytest.importorskip("statsmodels")
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    n = 760
    X = _design(n)
    rng = np.random.default_rng(8)
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.6 * e[i - 1] + rng.normal(0, 2)
    y = 100 + 6 * X[:, 2] - 4 * X[:, 3] + e
    ours = dynreg_forecast(dynreg_fit(y[:732], X[:732], 1, 1e-8), X[732:])
    ex = X[:, 2:4]
    fit = SARIMAX(y[:732], exog=ex[:732], order=(1, 0, 0), trend="c").fit(disp=False)
    ref = fit.forecast(28, exog=ex[732:])
    assert np.abs(ours - y[732:]).mean() <= 1.25 * np.abs(ref - y[732:]).mean() + 0.5


def test_cross_check_gbm_against_sklearn_hist_gradient_boosting():
    pytest.importorskip("sklearn")
    from sklearn.ensemble import HistGradientBoostingRegressor

    rng = np.random.default_rng(9)
    X = rng.uniform(0, 1, size=(5000, 5))
    y = np.sin(6 * X[:, 0]) + X[:, 1] * X[:, 2] * 3 + rng.normal(0, 0.2, 5000)
    ours = gbm_predict(gbm_fit(X[:4000], y[:4000], 200, 4, 0.1, 20, 1.0, 32, 1.0, 0), X[4000:])
    ref = HistGradientBoostingRegressor(max_iter=200, max_depth=4, learning_rate=0.1, min_samples_leaf=20,
                                        max_bins=32, early_stopping=False, random_state=0)
    ref.fit(X[:4000], y[:4000])
    mse_o = np.mean((ours - y[4000:]) ** 2)
    mse_r = np.mean((ref.predict(X[4000:]) - y[4000:]) ** 2)
    assert mse_o <= 1.3 * mse_r


def test_cross_check_gbm_against_lightgbm():
    pytest.importorskip("lightgbm")
    import lightgbm as lgb

    rng = np.random.default_rng(10)
    X = rng.uniform(0, 1, size=(5000, 5))
    y = 2 * (X[:, 0] > 0.4) + X[:, 3] + rng.normal(0, 0.2, 5000)
    ours = gbm_predict(gbm_fit(X[:4000], y[:4000], 150, 4, 0.1, 20, 1.0, 32, 1.0, 0), X[4000:])
    ref = lgb.LGBMRegressor(n_estimators=150, max_depth=4, num_leaves=16, learning_rate=0.1,
                            min_child_samples=20, max_bin=32, verbose=-1).fit(X[:4000], y[:4000])
    assert np.mean((ours - y[4000:]) ** 2) <= 1.3 * np.mean((ref.predict(X[4000:]) - y[4000:]) ** 2)


def test_cross_check_seasonal_models_against_prophet():
    pytest.importorskip("prophet")
    import pandas as pd
    from prophet import Prophet

    y = _seasonal(400, sd=2.0, seed=11)
    ds = pd.date_range("2020-01-01", periods=400, freq="D")
    m = Prophet(weekly_seasonality=True, yearly_seasonality=False, daily_seasonality=False)
    m.fit(pd.DataFrame({"ds": ds[:372], "y": y[:372]}))
    ref = m.predict(pd.DataFrame({"ds": ds[372:]}))["yhat"].to_numpy()
    ours = ets_forecast(ets_fit(y[:372], 7, 250), 28)
    assert np.abs(ours - y[372:]).mean() <= 1.25 * np.abs(ref - y[372:]).mean() + 0.5
