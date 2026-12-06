"""Scenario-based stochastic fleet model solved by the L-shaped (Benders) method with exact recourse duals.

Two-stage model: choose integer x[k, z] now, observe demand d_s, then deliver at least cost (penalty for
unmet units). For fixed x the recourse decomposes by zone into continuous knapsacks, so its value AND an
exact LP dual come from the greedy fill:  pi_s = marginal $/unit (penalty if any unmet), and the capacity
dual of type k is max(0, pi_s - unit_cost_k).  The multi-cut master is

    min  sum_k,z F_k x_kz + sum_z eta_z   s.t. first-stage limits,
         eta_z >= R_z(x^) + g_z(x^)'(x_.z - x^_.z)   for every visited x^,

solved as one branch-and-cut tree: LP cutting planes first, then lazy cuts at integral nodes.

Because R_z is convex in x (LP value function in the right-hand side), cuts never remove the optimum and
the master objective is a valid lower bound. Penalty mode only (hard demand uses the extensive form).
"""
from __future__ import annotations

import math
import time

import numpy as np

from .bnb import MILP, branch_and_bound
from .data import FleetInstance
from .fleet_model import (
    FleetSolution,
    allowed_pairs,
    greedy_allocation,
    pair_upper_bounds,
    plan_cost,
    recourse,
    validate_plan,
)
from .scenarios import ScenarioSet
from .simplex import lp_solve


def recourse_cut(inst: FleetInstance, X: np.ndarray, scen: ScenarioSet) -> tuple[np.ndarray, np.ndarray]:
    """Expected recourse value per zone R_z(X) and its subgradient dR_z/dX[k, z] (shape (Z,), (K, Z))."""
    rc = recourse(inst, X, scen.demand)
    p = scen.prob
    S = scen.demand.shape[0]
    value = np.einsum("s,skz,kz->z", p, rc["served"], inst.unit_cost) + inst.penalty * (p @ rc["unmet"])
    grad = np.zeros((inst.K, inst.Z))
    cap1 = inst.vehicle_cap()
    for z in range(inst.Z):
        pi = np.zeros(S)
        used = rc["served"][:, :, z] > 1e-9
        uc = inst.unit_cost[:, z]
        last_uc = np.where(used, uc[None, :], -np.inf).max(axis=1)
        pi = np.where(np.isfinite(last_uc), last_uc, 0.0)
        pi = np.where(rc["unmet"][:, z] > 1e-9, inst.penalty, pi)
        lam = np.maximum(0.0, pi[:, None] - uc[None, :])            # (S, K)
        lam = np.where((inst.trips[:, z] > 0)[None, :], lam, 0.0)
        grad[:, z] = -cap1[:, z] * (p @ lam)
    return value, grad


def solve_benders(inst: FleetInstance, scen: ScenarioSet, time_limit_s: float = 60.0, mip_gap: float = 1e-4,
                  node_limit: int = 5000, pivot_rule: str = "dantzig", max_iterations: int = 200,
                  method: str = "benders_saa", clock=time.perf_counter) -> FleetSolution:
    """L-shaped method: LP cutting-plane warm-up, then a single branch-and-cut tree with lazy Benders cuts.
    Status and gap come from the tree (OPTIMAL only if it was exhausted within mip_gap)."""
    if inst.hard_demand:
        raise ValueError("Benders path supports penalty mode only; use solve_fleet for hard demand")
    t0 = clock()
    pairs = allowed_pairs(inst)
    P, Z, K = len(pairs), inst.Z, inst.K
    n = P + Z
    c = np.concatenate([[inst.fixed_cost[k] for k, _ in pairs], np.ones(Z)])
    rows, rhs = [], []
    for k in range(K):
        idx = [i for i, (kk, _) in enumerate(pairs) if kk == k]
        if idx:
            r = np.zeros(n)
            r[idx] = 1.0
            rows.append(r)
            rhs.append(float(inst.available[k]))
    for z in range(Z):
        idx = [i for i, (k, zz) in enumerate(pairs) if zz == z and inst.is_ev[k]]
        if idx:
            r = np.zeros(n)
            for i in idx:
                r[i] = inst.charge_hours[pairs[i][0]]
            rows.append(r)
            rhs.append(float(inst.chargers[z] * inst.charger_window_hours))
    if inst.driver_pool is not None:
        r = np.zeros(n)
        r[:P] = 1.0
        rows.append(r)
        rhs.append(float(inst.driver_pool))
    for z in range(Z):
        if inst.min_vehicles[z] > 0:
            r = np.zeros(n)
            r[[i for i, (_, zz) in enumerate(pairs) if zz == z]] = -1.0
            rows.append(r)
            rhs.append(-float(inst.min_vehicles[z]))
    lb = np.zeros(n)
    ub = np.concatenate([pair_upper_bounds(inst, scen.demand, pairs), np.full(Z, np.inf)])
    integer = np.concatenate([np.ones(P, bool), np.zeros(Z, bool)])
    logs: list[dict] = []

    def to_X(xv: np.ndarray) -> np.ndarray:
        X = np.zeros((K, Z))
        for i, (k, z) in enumerate(pairs):
            X[k, z] = xv[i]
        return X

    def add_cuts(X: np.ndarray) -> float:
        val, grad = recourse_cut(inst, X, scen)
        for z in range(Z):
            r = np.zeros(n)
            const = val[z]
            for i, (k, zz) in enumerate(pairs):
                if zz == z:
                    r[i] = grad[k, z]
                    const -= grad[k, z] * X[k, z]
            r[P + z] = -1.0
            rows.append(r)                       # g'x - eta <= -const
            rhs.append(-const)
        return float(val.sum())

    Xg = greedy_allocation(inst, scen.demand.mean(axis=0) + scen.demand.std(axis=0))
    if validate_plan(inst, Xg):
        Xg = None
    if Xg is not None:
        add_cuts(Xg.astype(float))
    add_cuts(to_X(ub))
    lower = -math.inf
    # Phase 1: Kelley cutting planes on the LP relaxation of the master (cheap, tightens the root bound)
    for it in range(max_iterations):
        if clock() - t0 > time_limit_s / 3:
            break
        res = lp_solve(c, np.array(rows), np.array(rhs), bounds=list(zip(lb, ub, strict=True)),
                       pivot_rule=pivot_rule)
        if res.status != "OPTIMAL" or res.x is None:
            return FleetSolution(method, "INFEASIBLE", None, None, runtime_s=clock() - t0,
                                 scenario_id=scen.scenario_id)
        rsum = add_cuts(to_X(res.x))
        lower = max(lower, res.fun)
        logs.append({"iteration": it, "phase": "lp", "lower_bound": res.fun,
                     "eta_sum": float(res.x[P:].sum()), "recourse_sum": rsum})
        if rsum <= res.x[P:].sum() + 1e-6 * max(1.0, abs(rsum)):
            break

    # Phase 2: one branch-and-cut tree; integral nodes get lazy optimality cuts until eta_z >= R_z(x)
    def lazy(xv: np.ndarray):
        X = to_X(xv)
        val, grad = recourse_cut(inst, X, scen)
        new_rows, new_rhs = [], []
        for z in range(Z):
            if xv[P + z] >= val[z] - 1e-7 * max(1.0, abs(val[z])):
                continue
            r = np.zeros(n)
            const = val[z]
            for i, (k, zz) in enumerate(pairs):
                if zz == z:
                    r[i] = grad[k, z]
                    const -= grad[k, z] * X[k, z]
            r[P + z] = -1.0
            new_rows.append(r)
            new_rhs.append(-const)
        if not new_rows:
            return None
        return np.array(new_rows), np.array(new_rhs)

    init = None
    if Xg is not None:
        val, _ = recourse_cut(inst, Xg, scen)
        init = np.concatenate([[Xg[k, z] for k, z in pairs], val])
    milp = MILP(c, np.array(rows), np.array(rhs), np.zeros((0, n)), np.zeros(0), lb, ub, integer)
    left = max(0.0, time_limit_s - (clock() - t0))
    res = branch_and_bound(milp, time_limit_s=left, node_limit=node_limit, mip_gap=mip_gap,
                           pivot_rule=pivot_rule, initial_incumbent=init, lazy=lazy, clock=clock)
    logs.extend({"phase": "branch_and_cut", **e} for e in res.log)
    runtime = clock() - t0
    if res.x is None:
        return FleetSolution(method, res.status, None, None, res.best_bound, None, res.nodes, runtime,
                             res.limit_reason, None, scen.scenario_id, logs)
    X = np.round(to_X(res.x)).astype(int)
    exact = plan_cost(inst, X, scen.demand, scen.prob)["expected_total_cost"]
    bound = res.best_bound if res.best_bound is not None else lower
    gap = max(0.0, (exact - bound) / max(1e-9, abs(exact)))
    return FleetSolution(method, res.status, X, exact, bound, gap, res.nodes, runtime, res.limit_reason,
                         res.incumbent_source, scen.scenario_id, logs)
