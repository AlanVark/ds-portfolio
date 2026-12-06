import numpy as np
import pytest

from churn_engine.config import GBMConfig, LogisticConfig
from churn_engine.explain import linear_shap, reason_codes, sampling_shap
from churn_engine.models import HistGBM, LogisticIRLS, sigmoid


def test_linear_shap_is_exact_and_efficient():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 4))
    y = (rng.random(2000) < sigmoid(X @ np.array([1.0, -2.0, 0.5, 0.0]))).astype(int)
    m = LogisticIRLS(LogisticConfig(l2=0.1)).fit(X, y)
    phi, base = linear_shap(m, X[:50], X)
    assert np.allclose(phi.sum(1) + base, m.predict_margin(X[:50]), atol=1e-10)
    assert np.allclose(phi[:, 1], (m.coef[1] / m.scale[1]) * (X[:50, 1] - X[:, 1].mean()))


def test_sampling_shap_recovers_known_additive_attributions():
    g = [np.sin, np.square, lambda v: 3 * v, lambda v: np.zeros_like(v)]

    def f(Z):
        return sum(gj(Z[:, j]) for j, gj in enumerate(g))

    rng = np.random.default_rng(1)
    X = rng.normal(size=(10, 4))
    bg = rng.normal(size=(5, 4))
    phi, base = sampling_shap(f, X, bg, n_perm=10, seed=2)  # 10 = 2 x 5 background rows (balanced)
    exact = np.column_stack([gj(X[:, j]) - gj(bg[:, j]).mean() for j, gj in enumerate(g)])
    assert np.allclose(phi, exact, atol=1e-10)
    assert np.allclose(phi[:, 3], 0.0)
    assert np.allclose(phi.sum(1) + base, f(X), atol=1e-10)


def test_sampling_shap_on_stump_gbm_equals_exact_component_decomposition():
    """A boosted model of depth-1 trees is additive: f(x) = init + sum_j g_j(x_j). The permutation estimator
    must return g_j(x_j) - mean_bg g_j(z_j) exactly (with balanced background cycling)."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(3000, 3))
    y = (rng.random(3000) < sigmoid(np.sin(2 * X[:, 0]) + X[:, 1] ** 2 - 1)).astype(int)
    m = HistGBM(GBMConfig(n_trees=40, max_depth=1, min_leaf=20, learning_rate=0.2), seed=0).fit(X, y)
    Xe, bg = X[:8], X[100:104]
    phi, _ = sampling_shap(m.predict_margin, Xe, bg, n_perm=8, seed=1)

    def component(Z, j):
        Zb = m.binner.transform(Z)
        out = np.zeros(len(Z))
        for t in m.trees:
            if t["feature"][0] == j:
                out += np.where(Zb[:, j] <= t["thr"][0], t["value"][t["left"][0]], t["value"][t["right"][0]])
        return out

    exact = np.column_stack([component(Xe, j) - component(bg, j).mean() for j in range(3)])
    assert np.allclose(phi, exact, atol=1e-10)


def test_sampling_shap_is_efficient_for_interacting_gbm():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(2000, 4))
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int)
    m = HistGBM(GBMConfig(n_trees=20, max_depth=3, min_leaf=20), seed=0).fit(X, y)
    phi, base = sampling_shap(m.predict_margin, X[:20], X[500:520], n_perm=12, seed=0)
    assert np.allclose(phi.sum(1) + base, m.predict_margin(X[:20]), atol=1e-9)
    assert np.abs(phi[:, :2]).mean() > 5 * np.abs(phi[:, 2:]).mean()


def test_reason_codes_only_report_risk_increasing_features():
    phi = np.array([[0.5, -0.2, 0.1], [-0.1, -0.3, -0.2]])
    X = np.array([[200.0, 1.0, 0.0], [5.0, 3.0, 1.0]])
    codes = reason_codes(phi, X, ["recency_days", "log_n_invoices", "country_Germany"], k=3)
    assert [c["feature"] for c in codes[0]] == ["recency_days", "country_Germany"]
    assert codes[0][0]["reason"] == "days since last order" and codes[1] == []
    assert codes[0][0]["shap_logodds"] == pytest.approx(0.5)
    no_cal = reason_codes(phi, X, ["asof_month_sin", "log_n_invoices", "country_Germany"], k=3,
                          exclude=("asof_month_sin",))
    assert [c["feature"] for c in no_cal[0]] == ["country_Germany"]
