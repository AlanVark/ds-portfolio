import numpy as np
import pytest

from churn_engine.config import ForestConfig, GBMConfig, LogisticConfig
from churn_engine.metrics import roc_auc
from churn_engine.models import HistGBM, LogisticIRLS, RandomForestNP, RecencyBaseline, class_weights, sigmoid
from churn_engine.registry import RegistryError, load_artifact, save_artifact


def _logistic_data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    beta = np.array([1.5, -1.0, 0.0])
    y = (rng.random(n) < sigmoid(0.3 + X @ beta)).astype(int)
    return X, y, beta


def test_irls_recovers_coefficients_and_satisfies_first_order_conditions():
    X, y, beta = _logistic_data()
    m = LogisticIRLS(LogisticConfig(l2=0.0)).fit(X, y)
    assert m.converged
    raw = m.coef / m.scale
    assert np.allclose(raw, beta, atol=0.15)
    Z = np.column_stack([np.ones(len(X)), (X - m.mean) / m.scale])
    grad = Z.T @ (y - m.predict_proba(X))
    assert np.max(np.abs(grad)) < 1e-6


def test_l2_penalty_shrinks_coefficients():
    X, y, _ = _logistic_data()
    small = LogisticIRLS(LogisticConfig(l2=0.0)).fit(X, y)
    big = LogisticIRLS(LogisticConfig(l2=5000.0)).fit(X, y)
    assert np.linalg.norm(big.coef) < 0.5 * np.linalg.norm(small.coef)


def test_balanced_class_weights_equalise_class_mass():
    y = np.array([1] * 10 + [0] * 90)
    w = class_weights(y)
    assert w[y == 1].sum() == pytest.approx(w[y == 0].sum())
    assert np.allclose(class_weights(y, "none"), 1)


def test_tree_models_capture_an_interaction_logistic_cannot():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, size=(4000, 4))
    y = ((X[:, 0] * X[:, 1] > 0) ^ (rng.random(4000) < 0.1)).astype(int)
    tr, te = slice(0, 3000), slice(3000, None)
    lr = LogisticIRLS().fit(X[tr], y[tr])
    gcfg = GBMConfig(n_trees=60, learning_rate=0.2, max_depth=3, min_leaf=20)
    gbm = HistGBM(gcfg, seed=0).fit(X[tr], y[tr])
    rf = RandomForestNP(ForestConfig(n_trees=15, max_depth=6, min_leaf=10, max_features=1.0), seed=0).fit(
        X[tr], y[tr])
    a_lr, a_gbm, a_rf = (roc_auc(y[te], m.predict_proba(X[te])) for m in (lr, gbm, rf))
    assert a_lr < 0.6 and a_gbm > 0.85 and a_rf > 0.85


def test_gbm_squared_loss_fits_a_step_function():
    x = np.linspace(0, 1, 2000)[:, None]
    yv = np.where(x[:, 0] > 0.5, 2.0, -1.0)
    m = HistGBM(GBMConfig(n_trees=50, learning_rate=0.3, max_depth=1, min_leaf=5, l2=0.0, subsample=1.0),
                loss="squared").fit(x, yv)
    assert np.max(np.abs(m.predict_proba(x) - yv)) < 0.05


def test_recency_baseline_ranks_by_recency():
    X = np.array([[10.0], [200.0], [50.0], [300.0]])
    y = np.array([0, 1, 0, 1])
    b = RecencyBaseline().fit(np.vstack([X] * 10), np.tile(y, 10))
    p = b.predict_proba(X)
    assert np.argsort(p).tolist() == [0, 2, 1, 3]
    assert b.predict_rule(X).tolist() == [0, 1, 0, 1]


def test_registry_roundtrip_is_exact_and_detects_tampering(tmp_path):
    X, y, _ = _logistic_data(1500)
    models = {"lr": LogisticIRLS().fit(X, y),
              "gbm": HistGBM(GBMConfig(n_trees=10, min_leaf=20), seed=3).fit(X, y),
              "rf": RandomForestNP(ForestConfig(n_trees=4, max_depth=4), seed=3).fit(X, y),
              "base": RecencyBaseline().fit(X, y)}
    for name, m in models.items():
        save_artifact(m, tmp_path, name)
        back = load_artifact(tmp_path, name)
        assert np.array_equal(back.predict_proba(X), m.predict_proba(X)), name
    assert not list(tmp_path.glob("*.pkl"))
    npz = tmp_path / "gbm.npz"
    npz.write_bytes(npz.read_bytes()[:-8] + b"tampered")
    with pytest.raises(RegistryError):
        load_artifact(tmp_path, "gbm")
    with pytest.raises(RegistryError):
        load_artifact(tmp_path, "missing")


def test_logistic_matches_sklearn_reference():
    lm = pytest.importorskip("sklearn.linear_model")
    X, y, _ = _logistic_data()
    ours = LogisticIRLS(LogisticConfig(l2=1.0)).fit(X, y)
    Z = (X - ours.mean) / ours.scale
    ref = lm.LogisticRegression(C=1.0, tol=1e-10, max_iter=1000).fit(Z, y)
    assert np.allclose(ours.coef, ref.coef_[0], atol=1e-4)
    assert ours.intercept == pytest.approx(ref.intercept_[0], abs=1e-4)
