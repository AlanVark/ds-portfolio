import itertools

import numpy as np
import pytest

from fleet_opt.bnb import MILP, branch_and_bound, max_violation


def _knapsack():
    v = np.array([10, 13, 7, 8, 9, 6], float)
    w = np.array([5, 7, 4, 5, 6, 3], float)
    n = v.size
    return MILP(-v, w[None, :], np.array([15.0]), np.zeros((0, n)), np.zeros(0), np.zeros(n), np.ones(n) * 2,
                np.ones(n, bool)), v, w


def _brute(v, w, cap, ub):
    best = 0.0
    for x in itertools.product(*[range(ub + 1)] * v.size):
        x = np.array(x)
        if w @ x <= cap:
            best = max(best, float(v @ x))
    return best


def test_bounded_knapsack_matches_enumeration():
    milp, v, w = _knapsack()
    res = branch_and_bound(milp, mip_gap=0.0)
    assert res.status == "OPTIMAL" and res.is_optimal
    assert -res.objective == pytest.approx(_brute(v, w, 15, 2))
    assert np.allclose(res.x, np.round(res.x))          # integrality
    assert max_violation(milp, res.x) <= 1e-9


def test_infeasible_integer_program():
    milp = MILP(np.array([1.0]), np.zeros((0, 1)), np.zeros(0), np.array([[2.0]]), np.array([1.0]),
                np.zeros(1), np.array([5.0]), np.ones(1, bool))
    assert branch_and_bound(milp).status == "INFEASIBLE"


def test_unbounded_relaxation():
    milp = MILP(np.array([-1.0]), np.zeros((0, 1)), np.zeros(0), np.zeros((0, 1)), np.zeros(0),
                np.zeros(1), np.array([np.inf]), np.ones(1, bool))
    assert branch_and_bound(milp).status == "UNBOUNDED"


def test_node_limit_never_reports_optimal():
    milp, v, w = _knapsack()
    res = branch_and_bound(milp, node_limit=1)
    assert res.status == "NO_SOLUTION_TIMEOUT" and not res.is_optimal and res.x is None
    res2 = branch_and_bound(milp, node_limit=1, initial_incumbent=np.zeros(v.size))
    assert res2.status == "FEASIBLE_TIMEOUT" and not res2.is_optimal
    assert res2.gap > 0 and res2.best_bound <= res2.objective
    assert res2.limit_reason == "node_limit"


def test_time_limit_with_fake_clock():
    milp, v, _ = _knapsack()
    ticks = iter(np.arange(0, 1000, 1.0))
    res = branch_and_bound(milp, time_limit_s=2.5, initial_incumbent=np.zeros(v.size),
                           clock=lambda: float(next(ticks)))
    assert res.status == "FEASIBLE_TIMEOUT" and res.limit_reason == "time_limit"


def test_infeasible_initial_incumbent_is_ignored():
    milp, v, _ = _knapsack()
    res = branch_and_bound(milp, node_limit=1, initial_incumbent=np.full(v.size, 2.0))  # weight 60 > 15
    assert res.x is None and res.status == "NO_SOLUTION_TIMEOUT"
