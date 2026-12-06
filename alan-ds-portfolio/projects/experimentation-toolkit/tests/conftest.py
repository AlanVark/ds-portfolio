from pathlib import Path

import numpy as np
import pytest

from exptoolkit.config import Config, ExperimentConfig, load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
PROJECT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg() -> Config:
    """The committed default config."""
    return load_config(CONFIG_PATH)


@pytest.fixture
def make_cfg():
    """Factory: default config with section overrides (fast bootstrap by default)."""

    def _make(analysis: dict | None = None, validation: dict | None = None) -> Config:
        base = load_config(CONFIG_PATH)
        a = base.analysis.model_copy(update={"n_boot": 299, **(analysis or {})})
        v = base.validation.model_copy(update=validation or {})
        return base.model_copy(update={"analysis": a, "validation": v})

    return _make


@pytest.fixture
def make_exp():
    """Factory: validated ExperimentConfig built from the default with overrides (validators run)."""

    def _make(**overrides) -> ExperimentConfig:
        raw = load_config(CONFIG_PATH).experiment.model_dump(mode="json")
        raw.update(overrides)
        return ExperimentConfig.model_validate(raw)

    return _make


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
