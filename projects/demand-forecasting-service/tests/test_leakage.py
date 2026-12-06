"""Leakage tests: nothing observed after the forecast origin may change a forecast made at the origin."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from demand_forecast.features import LeakageError, gbm_feature_names, gbm_features, node_scale
from demand_forecast.forecasters import BASELINE, fit_model, predict_model
from demand_forecast.hierarchy import backtest_origins
from demand_forecast.probabilistic import expanding_conformal


def _poison_future(panel, origin, seed=0):
    """Copy of the panel where every demand value after the origin is replaced by noise."""
    rng = np.random.default_rng(seed)
    y, yt = panel.y.copy(), panel.y_train.copy()
    noise = rng.uniform(0, 1e4, size=y[:, origin + 1:].shape)
    y[:, origin + 1:] = noise
    yt[:, origin + 1:] = noise
    return replace(panel, y=y, y_train=yt)


def test_gbm_features_ignore_everything_after_the_origin(small_cfg, small_prep):
    p = small_prep["panel"]
    o = backtest_origins(p.n_obs, small_cfg.backtest)[0]
    H, lags = small_cfg.backtest.horizon, small_cfg.models.gbm.lags
    nn, hh = np.meshgrid(np.arange(len(p.nodes)), np.arange(1, H + 1), indexing="ij")
    sc = node_scale(p, o)
    a = gbm_features(p, nn.ravel(), o + hh.ravel(), o, sc, lags)
    b = gbm_features(_poison_future(p, o), nn.ravel(), o + hh.ravel(), o, sc, lags)
    assert np.array_equal(a, b, equal_nan=True)


def test_feature_builder_refuses_targets_beyond_min_lag(small_prep):
    p = small_prep["panel"]
    o = 300
    with pytest.raises(LeakageError):
        gbm_features(p, np.array([0]), np.array([o + 29]), o, np.ones(len(p.nodes)), [28, 35])


@pytest.mark.parametrize("name", [BASELINE, "ets", "dynreg", "gbm"])
def test_every_model_is_blind_to_the_future(small_cfg, small_prep, name):
    p = small_prep["panel"]
    o = backtest_origins(p.n_obs, small_cfg.backtest)[1]
    f_clean = predict_model(name, fit_model(name, p, o, small_cfg), p, o, small_cfg)
    q = _poison_future(p, o)
    f_poison = predict_model(name, fit_model(name, q, o, small_cfg), q, o, small_cfg)
    assert np.allclose(f_clean, f_poison)
    assert (f_clean >= 0).all()


def test_label_is_not_a_feature_and_lags_cover_the_horizon(small_cfg):
    names = gbm_feature_names(small_cfg.models.gbm.lags)
    lag_k = [int(n.split("_")[1]) for n in names if n.startswith("lag_")]
    assert min(lag_k) >= small_cfg.backtest.horizon
    assert not {"y", "sales", "target", "lag_0"} & set(names)


def test_conformal_quantiles_use_only_earlier_origins():
    rng = np.random.default_rng(3)
    rows = []
    for k, o in enumerate([100, 128, 156, 184]):
        for h in range(1, 29):
            rows.append({"origin": o, "t": o + h, "h": h, "level": "store", "y": 100 + rng.normal(0, 5),
                         "yhat": 100.0, "scale": 1.0})
    df = pd.DataFrame(rows)
    taus = [0.1, 0.5, 0.9]
    a = expanding_conformal(df, taus, 7, 2)
    poisoned = df.copy()
    poisoned.loc[poisoned["origin"] == 184, "y"] = 1e6  # actuals of the last origin
    b = expanding_conformal(poisoned, taus, 7, 2)
    cols = ["q10", "q50", "q90"]
    pd.testing.assert_frame_equal(a[a["origin"] < 184][cols], b[b["origin"] < 184][cols])


def test_backtest_origins_leave_a_full_horizon_of_actuals(small_cfg, small_prep):
    p = small_prep["panel"]
    origins = backtest_origins(p.n_obs, small_cfg.backtest)
    assert origins[-1] + small_cfg.backtest.horizon <= p.n_obs - 1
    assert np.all(np.diff(origins) == small_cfg.backtest.step)
