from pathlib import Path

import pytest

from reliability.cli import synthetic_data
from reliability.config import Config, load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
PROJECT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture
def make_cfg():
    """Factory: default config made fast (few trees, few bootstrap draws, small stream) + overrides."""

    def _make(**sections) -> Config:
        base = load_config(CONFIG_PATH)
        fast = {
            "n_boot": 60,
            "ai4i": {"gbm_trees": 60},
            "cmapss": {"gbm_trees": 40, "gbm_min_leaf": 20},
            "stream": {"n_devices": 40, "n_steps": 80, "drift_step": 50},
            "monitoring": {"min_resolved": 50},
        }
        for k, v in sections.items():
            if isinstance(v, dict):
                fast[k] = {**fast.get(k, {}), **v}
            else:
                fast[k] = v
        raw = base.model_dump()
        for k, v in fast.items():
            if isinstance(v, dict):
                raw[k] = {**raw[k], **v}
            else:
                raw[k] = v
        return Config.model_validate(raw)

    return _make


@pytest.fixture
def small_data():
    """Synthetic data in the real schemas (seeded; no raw files needed)."""
    return synthetic_data(seed=3)
