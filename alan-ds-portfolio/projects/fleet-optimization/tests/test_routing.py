import json
from dataclasses import replace

import numpy as np
import pytest

from fleet_opt.routing import (
    SolomonContractError,
    benchmark_row,
    distance_matrix,
    local_search,
    parse_solomon,
    route_feasible,
    solomon_i1,
    solve_vrptw,
    total_distance,
    validate_solution,
)


def test_parser_and_contract(c101):
    assert c101.n_customers == 10 and c101.capacity == 200 and c101.demand[0] == 0


@pytest.mark.parametrize("mutation,match", [
    ("dup_id", "unique"), ("over_capacity", "capacity"), ("unreachable", "unreachable"),
    ("ready_gt_due", "ready"),
])
def test_contract_violations_rejected(raw, mutation, match):
    d = json.loads(json.dumps(raw))
    c = d["customers"]
    if mutation == "dup_id":
        c[2]["id"] = 1
    elif mutation == "over_capacity":
        c[3]["demand"] = 500
    elif mutation == "unreachable":
        c[4]["due_time"] = 1
        c[4]["ready_time"] = 0
    else:
        c[5]["ready_time"], c[5]["due_time"] = 900, 800
    with pytest.raises(SolomonContractError, match=match):
        parse_solomon(d, "bad")


def test_trunc1_convention_truncates():
    D = distance_matrix(parse_solomon({"vehicle": {"number": 1, "capacity": 10}, "customers": [
        {"id": 0, "x": 0, "y": 0, "demand": 0, "ready_time": 0, "due_time": 100, "service_time": 0},
        {"id": 1, "x": 1, "y": 1, "demand": 1, "ready_time": 0, "due_time": 100, "service_time": 0}]}, "t"),
        "trunc1")
    assert D[0, 1] == pytest.approx(1.4)


def test_i1_routes_are_feasible(c101):
    D = distance_matrix(c101)
    routes = solomon_i1(c101, D)
    v = validate_solution(c101, routes)
    assert v["feasible"], v["violations"]
    assert all(route_feasible(r, c101, D) for r in routes)


def test_local_search_improves_and_stays_feasible(c101):
    D = distance_matrix(c101)
    start = solomon_i1(c101, D, alpha1=0.0)
    out, moves = local_search(start, c101, D, 5.0)
    assert validate_solution(c101, out)["feasible"]
    assert (len(out), total_distance(out, D)) <= (len(start), total_distance(start, D) + 1e-9)


def test_solver_is_deterministic(c101):
    a = solve_vrptw(c101, time_limit_s=10, rr_iterations=5)
    b = solve_vrptw(c101, time_limit_s=10, rr_iterations=5)
    assert a["routes"] == b["routes"]


def test_validator_catches_broken_routes(c101):
    D = distance_matrix(c101)
    good = solomon_i1(c101, D)
    assert validate_solution(c101, good, claimed_distance=total_distance(good, D))["feasible"]
    missing = [r[:] for r in good]
    missing[0] = missing[0][1:]
    assert any("not visited" in v for v in validate_solution(c101, missing)["violations"])
    dup = [r[:] for r in good]
    dup[-1] = dup[-1] + [good[0][0]]
    assert any("more than once" in v for v in validate_solution(c101, dup)["violations"])
    rev = [list(reversed(r)) for r in good]
    assert any("due" in v for v in validate_solution(c101, rev)["violations"])
    tiny = replace(c101, capacity=10.0)
    assert any("capacity" in v for v in validate_solution(tiny, good)["violations"])
    lie = validate_solution(c101, good, claimed_distance=total_distance(good, D) - 5)
    assert any("claimed distance" in v for v in lie["violations"])
    many = [[c] for r in good for c in r]
    assert any("vehicles available" in v for v in validate_solution(c101, many)["violations"])


def test_benchmark_row_gap_against_reference(c101):
    sol = solve_vrptw(c101, time_limit_s=5, rr_iterations=2)
    row = benchmark_row("solomon25_C101", c101, sol)   # reference of the 25-customer instance
    assert row["ref_distance"] == 191.3 and row["ref_convention"] == "trunc1"
    expected = round(100 * (row["distance_trunc1"] - 191.3) / 191.3, 2)
    assert row["gap_pct"] == pytest.approx(expected)
    assert np.isfinite(row["distance_double"]) and row["feasible_double"]
