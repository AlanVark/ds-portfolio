import pytest
from pydantic import ValidationError

from churn_engine.config import Config, load_config

from .conftest import CONFIG_PATH


def test_default_config_loads_and_is_strict():
    cfg = load_config(CONFIG_PATH)
    assert cfg.snapshots.horizon_days == 90
    assert "POST" in cfg.cleaning.non_product_codes
    with pytest.raises(ValidationError):
        Config.model_validate({"models": {"unknown_key": 1}})


@pytest.mark.parametrize("section,payload", [
    ("monitoring", {"psi_warn": 0.3, "psi_alert": 0.2}),
    ("evaluation", {"top_k_fracs": [0.0, 0.5]}),
    ("uplift", {"treatment_arm": "No E-Mail", "control_arm": "No E-Mail"}),
    ("decision", {"holdout_share": 1.5}),
])
def test_invalid_cross_field_values_are_rejected(section, payload):
    with pytest.raises(ValidationError):
        Config.model_validate({section: payload})
