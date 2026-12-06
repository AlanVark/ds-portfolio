import itertools

import numpy as np
import pytest

from fleet_opt.simplex import lp_solve


def test_textbook_lp_optimum():
    # max 3x + 5y  s.t. x <= 4, 2y <= 12, 3x + 2y <= 18  ->  (2, 6), 36  (Hillier & Lieberman)
    r = lp_solve([-3, -5], A_ub=[[1, 0], [0, 2], [3, 2]], b_ub=[4, 12, 18])
    assert r.status == "OPTIMAL"
    assert r.x.tolist() == pytest.approx([2, 6], abs=1e-9)
    assert r.fun == pytest.approx(-36)


def test_equality_and_greater_equal_rows_use_phase_one():
    r = lp_solve([1, 1], A_ub=[[-1, -1]], b_ub=[-3], A_eq=[[1, -1]], b_eq=[1])
    assert r.status == "OPTIMAL" and r.x.tolist() == pytest.approx([2, 1]) and r.fun == pytest.approx(3)


def test_degenerate_beale_example_bland_terminates():
    # Beale (1955) cycles under the textbook Dantzig rule; optimum -1.25 at x = (1, 0, 1, 0)
    A = [[0.25, -8, -1, 9], [0.5, -12, -0.5, 3], [0, 0, 1, 0]]
    c = [-0.75, 20, -0.5, 6]
    r = lp_solve(c, A_ub=A, b_ub=[0, 0, 1], pivot_rule="bland")
    assert r.status == "OPTIMAL" and r.fun == pytest.approx(-1.25)
    r2 = lp_solve(c, A_ub=A, b_ub=[0, 0, 1], pivot_rule="dantzig")
    assert r2.status == "OPTIMAL" and r2.fun == pytest.approx(-1.25)
    assert r2.pivot_rule_used == "bland"   # anti-cycling fallback kicked in


def test_unbounded_detected():
    assert lp_solve([-1, -1], A_ub=[[1, -1]], b_ub=[1]).status == "UNBOUNDED"


def test_infeasible_detected():
    assert lp_solve([1], A_ub=[[1], [-1]], b_ub=[1, -2]).status == "INFEASIBLE"
    assert lp_solve([1], bounds=[(3, 2)]).status == "INFEASIBLE"


def test_free_and_upper_bounded_variables():
    r = lp_solve([1, -1], A_ub=[[-1, 0]], b_ub=[5], bounds=[(None, None), (-2, 3)])
    assert r.status == "OPTIMAL" and r.x.tolist() == pytest.approx([-5, 3])


def test_redundant_equalities_are_dropped():
    r = lp_solve([1, 2], A_eq=[[1, 1], [2, 2]], b_eq=[4, 8])
    assert r.status == "OPTIMAL" and r.x.tolist() == pytest.approx([4, 0]) and r.fun == pytest.approx(4)


def _vertex_optimum(c, A, b):
    """Known optimum by enumerating all basic solutions of A x <= b, x >= 0 (2-3 variables)."""
    n = len(c)
    G = np.vstack([A, -np.eye(n)])
    h = np.concatenate([b, np.zeros(n)])
    best = np.inf
    for rows in itertools.combinations(range(len(h)), n):
        M = G[list(rows)]
        if abs(np.linalg.det(M)) < 1e-9:
            continue
        x = np.linalg.solve(M, h[list(rows)])
        if np.all(G @ x <= h + 1e-9):
            best = min(best, float(c @ x))
    return best


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_random_bounded_lps_match_vertex_enumeration(seed):
    rng = np.random.default_rng(seed)
    n, m = 3, 5
    A = rng.uniform(0.1, 2.0, (m, n))
    b = rng.uniform(5, 10, m)
    c = rng.uniform(-3, 1, n)
    r = lp_solve(c, A_ub=A, b_ub=b, pivot_rule="bland" if seed % 2 else "dantzig")
    assert r.status == "OPTIMAL"
    assert r.fun == pytest.approx(_vertex_optimum(c, A, b), abs=1e-7)


def test_matches_scipy_linprog():
    pytest.importorskip("scipy")
    from fleet_opt.adapters import scipy_linprog

    rng = np.random.default_rng(11)
    A = rng.uniform(-1, 2, (6, 4))
    b = rng.uniform(1, 5, 6)
    c = rng.uniform(-2, 1, 4)
    bounds = [(0, 3)] * 4
    status, fun = scipy_linprog(c, A_ub=A, b_ub=b, bounds=bounds)
    r = lp_solve(c, A_ub=A, b_ub=b, bounds=bounds)
    assert status == r.status == "OPTIMAL" and r.fun == pytest.approx(fun, abs=1e-7)
