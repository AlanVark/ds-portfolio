import tempfile
from pathlib import Path

import pytest

from demand_forecast.config import Config, load_config
from demand_forecast.m5io import read_m5
from demand_forecast.pipeline import prepare, run
from demand_forecast.simulate import simulate_m5

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
PROJECT_DIR = Path(__file__).resolve().parents[1]
FIXTURE_DIR = PROJECT_DIR / "tests" / "fixtures" / "m5_tiny"
_CACHE = {}

SMALL = {
    "simulation": {"n_days": 480, "stores": ["CA_1", "TX_1", "WI_1"], "items_per_dept": 3,
                   "unexpected_peak": {"store": "TX_1", "days_before_end": 45, "length": 3,
                                       "multiplier": 2.5},
                   "cold_start": {"store": "WI_2", "launch_days_before_end": 45, "ramp_days": 7},
                   "n_negative_cells": 5, "n_missing_cells": 5, "n_price_gaps": 3, "n_stockouts": 2,
                   "n_gross_errors": 1},
    "backtest": {"n_origins": 4, "min_calib_origins": 2},
    "models": {"ets": {"fit_window": 180, "max_iter": 60}, "dynreg": {"fit_window": 365, "yearly_k": 2},
               "gbm": {"n_trees": 25, "max_depth": 3, "train_window": 180, "min_leaf": 20}},
    "capacity": {"n_boot": 199},
}


def deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def build_cfg(**over) -> Config:
    """Default config with nested overrides, re-validated (so cross-field rules still apply)."""
    return Config.model_validate(deep_merge(load_config(CONFIG_PATH).model_dump(mode="json"), over))


@pytest.fixture
def make_cfg():
    """Factory: build_cfg(**overrides)."""
    return build_cfg


@pytest.fixture
def small_cfg():
    return build_cfg(**SMALL)


@pytest.fixture
def small_sim(small_cfg):
    if "sim" not in _CACHE:
        _CACHE["sim"] = simulate_m5(small_cfg.simulation)
    return _CACHE["sim"]


@pytest.fixture
def small_prep(small_cfg, small_sim):
    if "prep" not in _CACHE:
        _CACHE["prep"] = prepare(small_sim.sales, small_sim.calendar, small_sim.prices, small_cfg)
    return _CACHE["prep"]


@pytest.fixture
def small_run(small_cfg, small_sim):
    """One end-to-end run on the small synthetic snapshot, shared by the pipeline tests."""
    if "run" not in _CACHE:
        from demand_forecast.pipeline import write_artifacts

        out = Path(tempfile.mkdtemp(prefix="dfs_run_"))
        res = run(small_sim.sales, small_sim.calendar, small_sim.prices, small_cfg, out,
                  truth=small_sim.truth)
        run_dir = write_artifacts(res, out)
        _CACHE["run"] = (res, run_dir, out)
    return _CACHE["run"]


@pytest.fixture
def tiny():
    """The hand-made fixture in exact M5 file format: (sales, calendar, prices)."""
    return read_m5(FIXTURE_DIR, load_config(CONFIG_PATH).data)
