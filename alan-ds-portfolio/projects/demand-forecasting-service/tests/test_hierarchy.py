import numpy as np
import pytest

from demand_forecast.hierarchy import backtest_origins, coherence_error, reconcile, shrink_covariance


def test_panel_is_coherent_and_levels_are_complete(small_prep):
    p = small_prep["panel"]
    n = p.n_obs
    assert coherence_error(p.y[:, :n], p.S) < 1e-6
    assert coherence_error(p.y_train[:, :n], p.S) < 1e-6  # surge capping is bottom-level, then summed
    assert p.nodes[0] == "TOTAL" and (p.S[0] == 1).all()
    assert set(p.levels) == {"total", "state", "store", "store_cat"}
    assert np.isnan(p.y[:, n:]).all()  # future demand is unknown
    assert np.isfinite(p.exog["price_index"][:, n:]).all()  # planned prices are known in advance


@pytest.mark.parametrize("method", ["bottom_up", "ols", "wls_struct", "mint_shrink"])
def test_reconciliation_is_coherent_and_non_negative(small_prep, method):
    p = small_prep["panel"]
    rng = np.random.default_rng(0)
    yhat = np.abs(rng.normal(50, 20, size=(len(p.nodes), 28)))
    W = shrink_covariance(rng.normal(size=(200, len(p.nodes))))
    rec = reconcile(yhat, p.S, method, W)
    assert coherence_error(rec, p.S) < 1e-8
    assert (rec >= 0).all()


@pytest.mark.parametrize("method", ["ols", "wls_struct", "mint_shrink"])
def test_projection_leaves_coherent_forecasts_unchanged(small_prep, method):
    p = small_prep["panel"]
    rng = np.random.default_rng(1)
    coherent = p.S @ rng.uniform(5, 50, size=(p.S.shape[1], 10))
    W = shrink_covariance(rng.normal(size=(300, len(p.nodes))))
    assert np.allclose(reconcile(coherent, p.S, method, W), coherent, rtol=1e-8, atol=1e-8)


def test_shrinkage_covariance_is_positive_definite_with_few_samples():
    rng = np.random.default_rng(2)
    W = shrink_covariance(rng.normal(size=(10, 30)))  # fewer samples than series
    assert np.linalg.eigvalsh(W).min() > 0
    assert np.allclose(W, W.T)


def test_cold_start_store_is_routed_out_of_the_hierarchy(small_cfg, small_prep):
    p = small_prep["panel"]
    store = small_cfg.simulation.cold_start.store
    assert store in p.cold and store not in p.nodes
    origins = backtest_origins(p.n_obs, small_cfg.backtest)
    assert p.cold[store]["first"] > origins[0] - small_cfg.backtest.min_history_days
