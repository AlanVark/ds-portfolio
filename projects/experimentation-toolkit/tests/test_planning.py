from pathlib import Path

import pytest

from exptoolkit.config import load_config
from exptoolkit.design import sample_size_two_proportions
from exptoolkit.planning import build_plan, render_plan_markdown

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_default_plan_numbers_are_consistent(cfg):
    plan = build_plan(cfg.experiment)
    assert plan["family_size"] == 6
    n = sample_size_two_proportions(0.106, 0.01, 0.05 / 6, 0.8)
    assert plan["n_per_arm"]["No E-Mail"] == pytest.approx(n, rel=0.01)
    assert plan["n_total"] == sum(plan["n_per_arm"].values())
    assert plan["runtime_days"] >= cfg.experiment.min_runtime_days
    assert not plan["refused"]
    md = render_plan_markdown(plan)
    for section in ("Hypothesis and estimand", "Sample size", "Analysis plan", "Stopping rule", "Deviations"):
        assert section in md


def test_cluster_sequential_plan_inflates_for_design_effect_and_looks():
    exp = load_config(CONFIG_PATH.parent / "examples" / "store_rollout.yaml").experiment
    plan = build_plan(exp)
    assert plan["design_effect"] == pytest.approx(1 + 149 * 0.02)
    seq = plan["sequential"]
    assert seq["looks"] == 3 and 1.0 < seq["max_sample_inflation"] < 1.1
    assert seq["z_bounds"][0] > seq["z_bounds"][-1] > 1.96
    assert "z boundary" in render_plan_markdown(plan)


def test_refused_plan_is_marked():
    exp = load_config(CONFIG_PATH.parent / "examples" / "refuse_cluster_naive.yaml").experiment
    plan = build_plan(exp)
    assert plan["refused"] and "REFUSED" in render_plan_markdown(plan)
