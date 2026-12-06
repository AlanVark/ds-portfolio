import pytest
from pydantic import ValidationError

from demand_forecast.config import Config, load_config


def test_default_config_loads_and_is_frozen():
    cfg = load_config(CONFIG_PATH)
    assert cfg.backtest.horizon == 28
    assert min(cfg.models.gbm.lags) >= cfg.backtest.horizon
    with pytest.raises(ValidationError):
        cfg.backtest.horizon = 7


def test_unknown_key_is_rejected():
    with pytest.raises(ValidationError, match="extra"):
        Config.model_validate({"backtest": {"horizon": 28, "horizn": 14}})


def test_lag_shorter_than_horizon_is_rejected_as_leakage(make_cfg):
    with pytest.raises(ValidationError, match="leakage"):
        make_cfg(models={"gbm": {"lags": [7, 28]}})


def test_some_origins_must_be_evaluated(make_cfg):
    with pytest.raises(ValidationError, match="min_calib_origins"):
        make_cfg(backtest={"n_origins": 3, "min_calib_origins": 3})


def test_quantiles_must_include_median(make_cfg):
    with pytest.raises(ValidationError, match="0.5"):
        make_cfg(probabilistic={"quantiles": [0.1, 0.9]})


def test_critical_ratio_follows_cost_config(make_cfg):
    cfg = make_cfg(capacity={"cost_under_per_hour": 90.0, "cost_over_per_hour": 10.0})
    assert cfg.capacity.critical_ratio == pytest.approx(0.9)
