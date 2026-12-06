from pathlib import Path

import pytest

from churn_engine.config import Config, load_config
from churn_engine.pipeline import run
from churn_engine.synthetic import simulate_hillstrom, simulate_transactions

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
PROJECT_DIR = Path(__file__).resolve().parents[1]

_CACHE: dict = {}


def small_config(**synthetic) -> Config:
    """Default config with small models so the whole suite runs in about a minute."""
    base = load_config(CONFIG_PATH)
    upd = {
        "models": base.models.model_copy(update={
            "forest": base.models.forest.model_copy(update={"n_trees": 8, "max_depth": 5}),
            "gbm": base.models.gbm.model_copy(update={"n_trees": 25, "learning_rate": 0.15})}),
        "evaluation": base.evaluation.model_copy(update={"n_boot": 20}),
        "explain": base.explain.model_copy(update={"n_permutations": 8, "n_background": 16,
                                                   "n_global_sample": 16}),
        "decision": base.decision.model_copy(update={"budget_offers": 60}),
        "uplift": base.uplift.model_copy(update={"n_boot": 20, "gbm": base.uplift.gbm.model_copy(
            update={"n_trees": 20, "min_leaf": 100})}),
        "synthetic": base.synthetic.model_copy(update={"n_customers": 600, "n_hillstrom": 4000, **synthetic}),
    }
    return base.model_copy(update=upd)


@pytest.fixture
def make_cfg():
    """Factory for small, fast configs (synthetic overrides as keyword arguments)."""
    return small_config


@pytest.fixture
def sim_raw():
    """Dirty synthetic transactions in the raw Online Retail II schema (cached)."""
    if "raw" not in _CACHE:
        _CACHE["raw"] = simulate_transactions(small_config().synthetic)
    return _CACHE["raw"].copy()


@pytest.fixture
def sim_run():
    """One end-to-end pipeline run on synthetic data (cached: expensive)."""
    if "run" not in _CACHE:
        cfg = small_config()
        raw = simulate_transactions(cfg.synthetic)
        hill = simulate_hillstrom(cfg.synthetic.n_hillstrom, cfg.synthetic.seed)
        _CACHE["run"] = (run(raw, cfg, hill, "synthetic test"), raw, hill, cfg)
    return _CACHE["run"]
