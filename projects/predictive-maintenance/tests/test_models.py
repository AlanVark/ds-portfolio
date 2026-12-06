import numpy as np
import pytest

from reliability.models import HistGBM, LogisticIRLS, RidgeRegression, RuleBaseline, gbm_from_dict, sigmoid


def _logit_data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    beta = np.array([1.2, -0.8, 0.0])
    y = (rng.random(n) < sigmoid(-1.0 + X @ beta)).astype(float)
    return X, y, beta


def test_logistic_irls_recovers_known_coefficients():
    X, y, beta = _logit_data()
    m = LogisticIRLS(l2=0.0).fit(X, y)
    b0, b = m.original_scale_coef()
    assert b0 == pytest.approx(-1.0, abs=0.12)
    assert np.allclose(b, beta, atol=0.12)
    assert m.n_iter_ < 30


def test_logistic_l2_shrinks_coefficients():
    X, y, _ = _logit_data(500)
    small = np.abs(LogisticIRLS(l2=0.0).fit(X, y).coef_[1:]).sum()
    big = np.abs(LogisticIRLS(l2=500.0).fit(X, y).coef_[1:]).sum()
    assert big < small


def test_logistic_matches_sklearn():
    sk = pytest.importorskip("sklearn.linear_model")
    X, y, _ = _logit_data(1500, seed=2)
    Z = (X - X.mean(0)) / X.std(0)
    ours = LogisticIRLS(l2=2.0).fit(X, y)
    ref = sk.LogisticRegression(C=1 / 2.0, tol=1e-10, max_iter=1000).fit(Z, y)
    assert np.allclose(ours.coef_[1:], ref.coef_.ravel(), atol=1e-4)


def test_ridge_closed_form_recovers_coefficients():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 4))
    y = X @ np.array([1.0, 2.0, 0.0, -1.0]) + 3 + rng.normal(0, 0.1, 300)
    m = RidgeRegression(alpha=0.0).fit(X, y)
    assert np.allclose(m.predict(X[:5]), X[:5] @ np.array([1.0, 2.0, 0.0, -1.0]) + 3, atol=0.05)


def test_ridge_matches_sklearn():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 4))
    y = X @ np.array([1.0, 2.0, 0.0, -1.0]) + 3 + rng.normal(0, 0.1, 300)
    sk = pytest.importorskip("sklearn.linear_model")
    Z = (X - X.mean(0)) / X.std(0)
    r = RidgeRegression(alpha=5.0).fit(X, y)
    assert np.allclose(r.coef_, sk.Ridge(alpha=5.0).fit(Z, y).coef_, atol=1e-8)


def test_gbm_learns_interaction_that_logistic_cannot():
    rng = np.random.default_rng(3)
    X = rng.uniform(-1, 1, size=(4000, 2))
    y = ((X[:, 0] * X[:, 1]) > 0).astype(float)
    gbm = HistGBM(n_trees=60, lr=0.2, max_depth=2, min_leaf=10).fit(X[:3000], y[:3000])
    lr = LogisticIRLS(0.0).fit(X[:3000], y[:3000])
    acc_g = ((gbm.predict_proba(X[3000:]) > 0.5) == y[3000:]).mean()
    acc_l = ((lr.predict_proba(X[3000:]) > 0.5) == y[3000:]).mean()
    assert acc_g > 0.9 and acc_l < 0.65


def test_gbm_regression_and_serialisation_roundtrip():
    rng = np.random.default_rng(4)
    X = rng.uniform(0, 10, size=(2000, 3))
    y = np.sin(X[:, 0]) * 5 + X[:, 1]
    m = HistGBM(loss="squared", n_trees=80, lr=0.1, max_depth=3, min_leaf=10).fit(X, y)
    mse = np.mean((m.predict(X) - y) ** 2)
    assert mse < 0.1 * np.var(y)
    clone = gbm_from_dict(m.to_dict())
    assert np.allclose(clone.predict(X[:50]), m.predict(X[:50]))


def test_rule_baseline_flags_wear_and_power_band():
    names = ["tool_wear_min", "power_w"]
    rb = RuleBaseline(200, (3500, 9000), names)
    X = np.array([[50, 6000], [210, 6000], [50, 3000], [210, 9500]], float)
    assert rb.flags(X).tolist() == [False, True, True, True]
    assert rb.score(X)[3] > rb.score(X)[1]
