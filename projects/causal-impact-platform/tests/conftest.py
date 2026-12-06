from pathlib import Path

import pytest

from causal_impact.config import Config, load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
PROJECT_DIR = Path(__file__).resolve().parents[1]
FIXTURES = PROJECT_DIR / "tests" / "fixtures"
HILLSTROM_FIXTURE = FIXTURES / "hillstrom_sample.csv"


@pytest.fixture
def make_cfg():
    """Factory: default config with a fast bootstrap and optional simulation overrides."""

    def _make(n_boot: int = 199, estimation: dict | None = None, **sim) -> Config:
        base = load_config(CONFIG_PATH)
        est = base.estimation.model_copy(update={"n_boot": n_boot, **(estimation or {})})
        return base.model_copy(update={"estimation": est,
                                       "simulation": base.simulation.model_copy(update=sim)})

    return _make
