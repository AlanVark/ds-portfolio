from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from kpi_diagnostics.config import Config, DataConfig, SimulationConfig, load_config

from .conftest import CONFIG_PATH


def test_default_config_loads_and_resolves_metrics_file():
    cfg = load_config(CONFIG_PATH)
    assert cfg.data.metric == "cost_per_package"
    assert cfg.data.metrics_file.endswith("metrics.yml")
    assert Path(cfg.data.metrics_file).exists()


def test_unknown_keys_are_rejected():
    with pytest.raises(ValidationError):
        Config.model_validate({"data": {"snapshot": "2026-11-14T00:00:00Z"}})


def test_overlapping_periods_rejected():
    with pytest.raises(ValidationError, match="before comparison_period"):
        DataConfig(base_period=(date(2026, 9, 13), date(2026, 10, 17)),
                   comparison_period=(date(2026, 10, 11), date(2026, 11, 7)))


def test_periods_must_be_whole_weeks():
    with pytest.raises(ValidationError, match="whole weeks"):
        DataConfig(base_period=(date(2026, 9, 13), date(2026, 10, 9)))


def test_snapshot_must_be_timezone_aware():
    with pytest.raises(ValidationError, match="timezone"):
        DataConfig(snapshot_ts="2026-11-14T00:00:00")


def test_early_snapshot_must_precede_snapshot():
    with pytest.raises(ValidationError, match="early_snapshot_ts"):
        DataConfig(snapshot_ts="2026-11-08T00:00:00Z", early_snapshot_ts="2026-11-09T00:00:00Z")


def test_simulation_rejects_unknown_sites_and_outage_on_policy_site():
    with pytest.raises(ValidationError, match="do not exist"):
        SimulationConfig(policy_sites=["S99"])
    with pytest.raises(ValidationError, match="outage_site"):
        SimulationConfig(outage_site="S03")
