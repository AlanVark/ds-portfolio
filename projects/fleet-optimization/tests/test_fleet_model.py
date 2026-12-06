import numpy as np
import pytest

from fleet_opt.data import build_instance, clean_vehicle_types, clean_zones, sample_network, toy_tables
from fleet_opt.fleet_model import (
    brute_force,
    build_fleet_milp,
    greedy_allocation,
    plan_cost,
    recourse,
    solve_fleet,
    validate_plan,
)
from fleet_opt.scenarios import demand_scenarios
from fleet_opt.simplex import lp_solve
from fleet_opt.stochastic import recourse_cut, solve_benders


def _inst(cfg, tables=None, **changes):
    v, z = tables if tables is not None else sample_network()
    inst = build_instance(clean_vehicle_types(v)[0], clean_zones(z)[0], cfg.model)
    return inst.with_changes(**changes) if changes else inst


def test_toy_exact_bnb_and_benders_match_brute_force(make_cfg):
    inst = _inst(make_cfg(), toy_tables())
    sc = demand_scenarios(inst.p50, inst.p90, 4, 0.5, 1, sampling="lhs")
    X_bf, obj_bf = brute_force(inst, sc)
    bb = solve_fleet(inst, sc, mip_gap=0.0, seed_with_greedy=False)
    bd = solve_benders(inst, sc, mip_gap=1e-9)
    assert bb.status == "OPTIMAL" and bd.status == "OPTIMAL"
    assert bb.objective == pytest.approx(obj_bf, rel=1e-9)
    assert bd.objective == pytest.approx(obj_bf, rel=1e-9)


def test_benders_equals_extensive_form_on_sample_network(make_cfg):
    inst = _inst(make_cfg())
    sc = demand_scenarios(inst.p50, inst.p90, 3, 0.5, 5, sampling="lhs")
    ext = solve_fleet(inst, sc, mip_gap=1e-9, time_limit_s=60)
    bd = solve_benders(inst, sc, mip_gap=1e-9, time_limit_s=60)
    assert ext.status == bd.status == "OPTIMAL"
    assert ext.objective == pytest.approx(bd.objective, rel=1e-7)


def test_solution_is_integral_feasible_and_deterministic(make_cfg):
    inst = _inst(make_cfg())
    sc = demand_scenarios(inst.p50, inst.p90, 40, 0.5, 3, sampling="lhs")
    a = solve_benders(inst, sc)
    b = solve_benders(inst, sc)
    assert a.X.dtype.kind == "i" and validate_plan(inst, a.X) == []
    assert np.array_equal(a.X, b.X) and a.objective == b.objective


def test_availability_limit_is_respected(make_cfg):
    inst = _inst(make_cfg())
    avail = inst.available.copy()
    avail[inst.types.index("ev_van")] = 1
    alt = inst.with_changes(available=avail)
    sol = solve_benders(alt, demand_scenarios(alt.p50, alt.p90, 30, 0.5, 2, sampling="lhs"))
    assert sol.X[alt.types.index("ev_van")].sum() <= 1 and validate_plan(alt, sol.X) == []


def test_no_chargers_means_no_evs(make_cfg):
    inst = _inst(make_cfg())
    alt = inst.with_changes(chargers=np.zeros(inst.Z, int))
    sol = solve_benders(alt, demand_scenarios(alt.p50, alt.p90, 30, 0.5, 2, sampling="lhs"))
    assert sol.X[alt.is_ev].sum() == 0


def test_hard_demand_infeasible_reports_infeasible(make_cfg):
    inst = _inst(make_cfg(model={"demand_mode": "hard"}))
    big = demand_scenarios(inst.p50 * 6, inst.p90 * 6, 2, 0.5, 1)
    res = solve_fleet(inst, big, time_limit_s=10)
    assert res.status == "INFEASIBLE" and res.X is None


def test_recourse_greedy_equals_lp_with_fixed_plan(make_cfg):
    inst = _inst(make_cfg())
    sc = demand_scenarios(inst.p50, inst.p90, 3, 0.5, 9)
    model = build_fleet_milp(inst, sc)
    X = greedy_allocation(inst, inst.p50)
    lb, ub = model.milp.lb.copy(), model.milp.ub.copy()
    for p, (k, z) in enumerate(model.pairs):
        lb[p] = ub[p] = X[k, z]
    r = lp_solve(model.milp.c, model.milp.A_ub, model.milp.b_ub, model.milp.A_eq, model.milp.b_eq,
                 list(zip(lb, ub, strict=True)))
    assert r.status == "OPTIMAL"
    assert r.fun == pytest.approx(plan_cost(inst, X, sc.demand, sc.prob)["expected_total_cost"], rel=1e-9)


def test_benders_cut_is_a_global_underestimator(make_cfg):
    inst = _inst(make_cfg())
    sc = demand_scenarios(inst.p50, inst.p90, 50, 0.5, 4)
    rng = np.random.default_rng(0)
    X0 = greedy_allocation(inst, inst.p50).astype(float)
    val, grad = recourse_cut(inst, X0, sc)
    for _ in range(20):
        X1 = np.where(inst.trips > 0, rng.integers(0, 4, X0.shape), 0)
        v1, _ = recourse_cut(inst, X1, sc)
        lin = val + ((X1 - X0) * grad).sum(axis=0)
        assert np.all(v1 >= lin - 1e-6)


def test_greedy_respects_all_first_stage_limits(make_cfg):
    inst = _inst(make_cfg())
    for target in (inst.p50, inst.p90, inst.p90 * 3):
        assert validate_plan(inst, greedy_allocation(inst, target)) == []


def test_validator_catches_each_violation(make_cfg):
    inst = _inst(make_cfg())
    ok = greedy_allocation(inst, inst.p50)
    bike, airport = inst.types.index("cargo_bike"), inst.zones.index("airport")
    ev = inst.types.index("ev_van")
    bad = ok.copy()
    bad[bike, airport] = 1
    assert any("cannot serve" in v for v in validate_plan(inst, bad))
    bad = ok.copy()
    bad[ev, 0] = inst.available[ev] + 1
    assert any("available" in v for v in validate_plan(inst, bad))
    assert any("charging" in v for v in validate_plan(inst, bad))
    bad = ok.copy()
    bad[:, 1] = 0
    assert any("coverage" in v for v in validate_plan(inst, bad))
    assert any("non-integer" in v for v in validate_plan(inst, ok + 0.5))


def test_recourse_uses_cheapest_types_first(make_cfg):
    inst = _inst(make_cfg())
    X = np.where(inst.trips > 0, 5, 0)
    rc = recourse(inst, X, inst.p50[None, :])
    for z in range(inst.Z):
        ks = [k for k in np.argsort(inst.unit_cost[:, z]) if inst.trips[k, z] > 0]
        served = rc["served"][0, ks, z]
        caps = rc["capacity"][0, ks, z]
        partial = np.flatnonzero(served < caps - 1e-9)
        if partial.size:   # every type after the first partially used one is idle
            assert np.all(served[partial[0] + 1:] == 0)


def test_matches_scipy_milp_on_fleet_model(make_cfg):
    pytest.importorskip("scipy")
    from fleet_opt.adapters import scipy_milp

    inst = _inst(make_cfg())
    sc = demand_scenarios(inst.p50, inst.p90, 3, 0.5, 8, sampling="lhs")
    status, _, fun = scipy_milp(build_fleet_milp(inst, sc).milp)
    ours = solve_fleet(inst, sc, mip_gap=1e-9, time_limit_s=60)
    assert status == "OPTIMAL" and ours.status == "OPTIMAL"
    assert ours.objective == pytest.approx(fun, rel=1e-6)
