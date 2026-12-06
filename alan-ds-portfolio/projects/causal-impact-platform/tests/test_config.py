import pytest
from pydantic import ValidationError

from causal_impact.config import Config, DataConfig, SimulationConfig, load_config

from .conftest import CONFIG_PATH


def test_default_config_loads():
    cfg = load_config(CONFIG_PATH)
    assert cfg.data.outcome == "cost_per_unit"
    assert cfg.estimation.n_boot >= 49


def test_unknown_keys_are_rejected():
    with pytest.raises(ValidationError):
        Config.model_validate({"data": {"outcome": "y", "typo_field": 1}})


def test_outcome_cannot_be_a_covariate():
    with pytest.raises(ValidationError):
        DataConfig(outcome="cost_per_unit", covariates=["cost_per_unit"])


def test_truth_column_cannot_be_a_covariate():
    with pytest.raises(ValidationError):
        DataConfig(covariates=["true_effect"])


def test_simulation_must_leave_never_treated_units():
    with pytest.raises(ValidationError):
        SimulationConfig(cohorts=[10, 20], cohort_share=[0.5, 0.5])
