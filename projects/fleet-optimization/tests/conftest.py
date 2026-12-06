import json
from pathlib import Path

import pytest

from fleet_opt.config import Config, load_config
from fleet_opt.routing import load_solomon

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
PROJECT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture
def make_cfg():
    """Factory: default config shrunk for fast tests, with optional per-section overrides."""

    def _make(**sections) -> Config:
        base = load_config(CONFIG_PATH)
        fast = {
            "scenarios": {"n_in_sample": 60, "n_extensive": 4, "n_out_of_sample": 1000},
            "solver": {"time_limit_s": 15.0},
            "routing": {"instances": ["solomon10_C101", "solomon12_R101"], "rr_iterations": 5,
                        "time_limit_s": 10.0, "n_local_search_starts": 2},
            "analysis": {"penalty_grid": [6.0, 25.0], "ev_fixed_cost_multipliers": [0.8, 1.2],
                         "demand_multipliers": [1.0, 1.2], "sensitivity_time_limit_s": 5.0},
        }
        upd = {}
        for name in ("model", "scenarios", "solver", "routing", "analysis", "decision"):
            vals = {**fast.get(name, {}), **sections.get(name, {})}
            upd[name] = getattr(base, name).model_copy(update=vals)
        return base.model_copy(update=upd)

    return _make


@pytest.fixture
def fixtures_dir():
    return PROJECT_DIR / "tests" / "fixtures"


@pytest.fixture
def c101(fixtures_dir):
    """First 10 customers of Solomon C101 (benchmark data, see data/README.md)."""
    return load_solomon(fixtures_dir / "solomon" / "solomon10_C101.json")


@pytest.fixture
def raw(fixtures_dir):
    with open(fixtures_dir / "solomon" / "solomon10_C101.json", encoding="utf-8") as fh:
        return json.load(fh)
