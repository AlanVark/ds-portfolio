import numpy as np
import pandas as pd
import pytest

from fleet_opt.data import (
    InfeasibleInputError,
    build_instance,
    clean_vehicle_types,
    clean_zones,
    sample_network,
)
from fleet_opt.fleet_model import FleetSolution, greedy_allocation
from fleet_opt.service import classify, recommend


def test_recommendation_is_validated_and_needs_approval(make_cfg):
    v, z = sample_network()
    rec = recommend(v, z, make_cfg())
    assert rec["status"] == "OPTIMAL" and rec["is_optimal"]
    assert rec["validation"]["violations"] == []
    assert rec["approval"]["required"] is True and "approve" in rec["approval"]["note"]
    assert rec["scenario_id"].startswith("scn-")
    assert sum(r["vehicles"] for r in rec["plan"]) == rec["objective_breakdown"]["vehicles"]
    assert {"greedy_p90", "greedy_p50"} <= set(rec["alternatives"])


def test_timeout_is_never_presented_as_optimal(make_cfg):
    v, z = sample_network()
    rec = recommend(v, z, make_cfg(), time_limit_s=1e-6)
    assert rec["status"] in ("FEASIBLE_TIMEOUT", "FALLBACK_HEURISTIC")
    assert rec["is_optimal"] is False and "NOT" in rec["label"]
    assert rec["validation"]["violations"] == []


def test_node_limited_extensive_solve_is_not_optimal(make_cfg):
    v, z = sample_network()
    cfg = make_cfg(model={"demand_mode": "hard"}, solver={"node_limit": 1})
    try:
        rec = recommend(v, z, cfg)
    except InfeasibleInputError:
        return  # refusing is also acceptable; presenting it as optimal is not
    assert rec["status"] != "OPTIMAL" and not rec["is_optimal"]


def test_unreachable_zone_is_refused_with_reason(make_cfg):
    v, z = sample_network()
    far = pd.concat([z, pd.DataFrame([["island", 200.0, 0.0, 50, 70, 8, 18, 0, 5, 1.0]], columns=z.columns)],
                    ignore_index=True)
    with pytest.raises(InfeasibleInputError, match="zone 'island' cannot be served"):
        recommend(v, far, make_cfg())


def test_hard_demand_above_fleet_capacity_is_refused(make_cfg):
    v, z = sample_network()
    z = z.assign(demand_p50=z["demand_p50"] * 10, demand_p90=z["demand_p90"] * 10)
    with pytest.raises(InfeasibleInputError, match="hard demand"):
        recommend(v, z, make_cfg(model={"demand_mode": "hard"}))


def test_invalid_solver_plan_is_discarded_for_flagged_fallback(make_cfg):
    v, z = sample_network()
    inst = build_instance(clean_vehicle_types(v)[0], clean_zones(z)[0], make_cfg().model)
    bad = np.where(inst.trips > 0, 50, 0)        # violates availability and drivers
    sol = FleetSolution("milp", "OPTIMAL", bad, 1.0)
    status, X, notes = classify(sol, inst, greedy_allocation(inst, inst.p90), inst.p50[None, :], 0.02)
    assert status == "FALLBACK_HEURISTIC" and any("discarded" in n for n in notes)
    assert not np.array_equal(X, bad)
