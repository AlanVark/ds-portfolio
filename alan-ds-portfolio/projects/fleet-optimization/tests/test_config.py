import pytest
from pydantic import ValidationError

from fleet_opt.config import Config, load_config

from .conftest import CONFIG_PATH


def test_default_config_loads():
    cfg = load_config(CONFIG_PATH)
    assert cfg.model.demand_mode == "penalty"
    assert cfg.scenarios.n_out_of_sample >= 1000


def test_unknown_key_rejected():
    with pytest.raises(ValidationError):
        Config.model_validate({"model": {"penalty": 3}})


def test_gap_threshold_must_not_be_below_solver_gap():
    with pytest.raises(ValidationError, match="max_gap_for_recommendation"):
        Config.model_validate({"solver": {"mip_gap": 0.05}, "decision": {"max_gap_for_recommendation": 0.01}})


def test_invalid_alpha_grid_rejected():
    with pytest.raises(ValidationError, match="alpha1s"):
        Config.model_validate({"routing": {"alpha1s": [1.5]}})
