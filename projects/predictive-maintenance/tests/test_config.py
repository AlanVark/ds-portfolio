import pytest
from pydantic import ValidationError

from reliability.config import Config, load_config

from .conftest import CONFIG_PATH


def test_default_config_loads_and_is_strict():
    cfg = load_config(CONFIG_PATH)
    assert cfg.cmapss.rul_cap == 125
    assert set(cfg.ai4i.forbidden_features) == {"twf", "hdf", "pwf", "osf", "rnf"}
    with pytest.raises(ValidationError):
        Config.model_validate({"unknown_section": {}})


def test_label_components_cannot_be_features():
    with pytest.raises(ValidationError, match="failure-mode"):
        Config.model_validate({"ai4i": {"features": ["torque_nm", "twf"]}})
    with pytest.raises(ValidationError):
        Config.model_validate({"ai4i": {"features": ["machine_failure"]}})


@pytest.mark.parametrize("section,values", [
    ("costs", {"inspection": 6000.0, "missed_failure": 5000.0}),
    ("cmapss", {"lead_time": 40, "alert_rul": 30}),
    ("cmapss", {"false_alarm_rul": 20, "alert_rul": 30}),
    ("monitoring", {"psi_warn": 0.3, "psi_alert": 0.2}),
    ("ai4i", {"train_frac": 0.8, "calib_frac": 0.19}),
])
def test_cross_field_rules(section, values):
    with pytest.raises(ValidationError):
        Config.model_validate({section: values})
