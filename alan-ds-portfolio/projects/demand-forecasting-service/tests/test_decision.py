import numpy as np
import pandas as pd
import pytest

from demand_forecast.capacity import (
    capacity_plan,
    compare_policies,
    critical_ratio,
    headcount,
    labour_hours,
    operating_cost,
)
from demand_forecast.config import load_config
from demand_forecast.evaluation import release_gate

BASE = {"seasonal_naive": {"mase": 1.00, "pinball": 0.50}}


def test_gate_picks_lowest_pinball_among_passing_candidates():
    m = {**BASE, "ets": {"mase": 0.90, "pinball": 0.45}, "gbm": {"mase": 0.95, "pinball": 0.40},
         "dynreg": {"mase": 1.10, "pinball": 0.30}}
    g = release_gate(m, "seasonal_naive", 0.02)
    assert g["champion"] == "gbm" and not g["fallback"]
    assert not g["candidates"]["dynreg"]["passes"]  # best pinball but worse MASE: blocked


def test_gate_falls_back_to_seasonal_naive_when_nothing_beats_it():
    m = {**BASE, "ets": {"mase": 0.99, "pinball": 0.495}, "gbm": {"mase": 1.20, "pinball": 0.60}}
    g = release_gate(m, "seasonal_naive", 0.02)  # ets improves by only 1%: below the 2% margin
    assert g["champion"] == "seasonal_naive" and g["fallback"]
    assert "fallback" in g["reason"]


def test_gate_requires_both_metrics():
    m = {**BASE, "ets": {"mase": 0.80, "pinball": 0.55}}
    assert release_gate(m, "seasonal_naive", 0.0)["fallback"]


def test_critical_ratio_hours_and_headcount():
    assert critical_ratio(75, 25) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        critical_ratio(0, 1)
    assert labour_hours([100.0], 10.0)[0] == 10.0
    assert np.array_equal(headcount([8.0, 8.1, 0.0], 8.0), [1, 2, 0])


def test_newsvendor_quantile_minimises_simulated_cost():
    cap = load_config(CONFIG_PATH).capacity  # cu = 75, co = 25 -> tau* = 0.75
    rng = np.random.default_rng(0)
    demand = rng.gamma(4.0, 25.0, 200_000)
    taus = np.arange(0.5, 0.96, 0.05)
    costs = [operating_cost(demand, labour_hours(np.quantile(demand, t), cap.units_per_hour), cap).mean()
             for t in taus]
    assert taus[int(np.argmin(costs))] == pytest.approx(cap.critical_ratio, abs=0.051)


def test_policy_comparison_bootstrap_ci_brackets_the_difference():
    cap = load_config(CONFIG_PATH).capacity
    rng = np.random.default_rng(1)
    d = rng.gamma(4.0, 25.0, 2000)
    blocks = np.repeat(np.arange(40), 50)
    pol = {"ref": labour_hours(np.full(d.size, 100.0), 10), "high": labour_hours(np.full(d.size, 125.0), 10)}
    out = compare_policies(pol, d, blocks, "ref", cap)
    p = out["policies"]["high"]
    assert p["diff_ci95"][0] <= p["diff_vs_reference"] <= p["diff_ci95"][1]
    assert out["n_blocks"] == 40


def test_capacity_plan_has_staffing_columns():
    cap = load_config(CONFIG_PATH).capacity
    fc = pd.DataFrame({"node": ["CA_1"] * 2, "forecast_origin": "2016-01-01",
                       "target_date": ["2016-01-02", "2016-01-03"], "horizon": [1, 2], "model_version": "x",
                       "q50": [100.0, 120.0], "q75": [130.0, 150.0]})
    plan = capacity_plan(fc, 0.75, cap)
    assert list(plan["labour_hours"]) == [13.0, 15.0]
    assert list(plan["headcount"]) == [2, 2]
    assert (plan["demand_units_q"] >= plan["p50_units"]).all()
