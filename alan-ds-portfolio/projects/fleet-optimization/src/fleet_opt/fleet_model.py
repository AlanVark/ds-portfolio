"""Fleet mix and allocation model: MILP construction, exact recourse, greedy baseline, brute force, solve.

Decision: x[k, z] = integer number of vehicles of type k based in zone z for the day.
Recourse (per demand scenario s): w[k, z, s] units delivered, u[z, s] units unmet (penalised or forbidden).
See reports/formulation.md for the full mathematical statement.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from .bnb import MILP, branch_and_bound
from .data import FleetInstance
from .scenarios import ScenarioSet


@dataclass
class FleetModel:
    inst: FleetInstance
    scen: ScenarioSet
    pairs: list[tuple[int, int]]
    milp: MILP

    @property
    def P(self) -> int:
        return len(self.pairs)

    @property
    def S(self) -> int:
        return self.scen.demand.shape[0]

    def to_matrix(self, xvec: np.ndarray) -> np.ndarray:
        X = np.zeros((self.inst.K, self.inst.Z), int)
        for i, (k, z) in enumerate(self.pairs):
            X[k, z] = int(round(xvec[i]))
        return X


@dataclass
class FleetSolution:
    method: str
    status: str
    X: np.ndarray | None
    objective: float | None
    best_bound: float | None = None
    gap: float | None = None
    nodes: int = 0
    runtime_s: float = 0.0
    limit_reason: str | None = None
    incumbent_source: str | None = None
    scenario_id: str = ""
    log: list[dict] = field(default_factory=list)


def allowed_pairs(inst: FleetInstance) -> list[tuple[int, int]]:
    """(k, z) combinations that can run at least one trip."""
    return [(k, z) for k in range(inst.K) for z in range(inst.Z) if inst.trips[k, z] > 0]


def pair_upper_bounds(inst: FleetInstance, demand: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    """Valid upper bounds: availability, chargers, and 'no more vehicles than needed to carry max demand'."""
    cap = inst.vehicle_cap()
    dmax = demand.max(axis=0)
    ub = np.zeros(len(pairs))
    for i, (k, z) in enumerate(pairs):
        need = max(math.ceil(dmax[z] / cap[k, z] - 1e-9), int(inst.min_vehicles[z]))
        u = min(int(inst.available[k]), need)
        if inst.is_ev[k]:
            fits = inst.chargers[z] * inst.charger_window_hours / inst.charge_hours[k]
            u = min(u, int(math.floor(fits + 1e-9)))
        if inst.driver_pool is not None:
            u = min(u, inst.driver_pool)
        ub[i] = max(u, 0)
    return ub


def build_fleet_milp(inst: FleetInstance, scen: ScenarioSet) -> FleetModel:
    """Assemble c, A_ub, b_ub, A_eq, b_eq and bounds for the scenario-based (SAA) model."""
    pairs = allowed_pairs(inst)
    P, Z, K = len(pairs), inst.Z, inst.K
    D = scen.demand
    S = D.shape[0]
    n = P + S * P + S * Z
    iw = lambda s, p: P + s * P + p  # noqa: E731
    iu = lambda s, z: P + S * P + s * Z + z  # noqa: E731
    cap = inst.vehicle_cap()
    c = np.zeros(n)
    for p, (k, z) in enumerate(pairs):
        c[p] = inst.fixed_cost[k]
        for s in range(S):
            c[iw(s, p)] = scen.prob[s] * inst.unit_cost[k, z]
    for s in range(S):
        for z in range(Z):
            c[iu(s, z)] = scen.prob[s] * inst.penalty
    rows, rhs = [], []
    for s in range(S):                       # w_ps <= cap_p * x_p
        for p, (k, z) in enumerate(pairs):
            r = np.zeros(n)
            r[iw(s, p)] = 1.0
            r[p] = -cap[k, z]
            rows.append(r)
            rhs.append(0.0)
    for k in range(K):                       # availability
        idx = [p for p, (kk, _) in enumerate(pairs) if kk == k]
        if idx:
            r = np.zeros(n)
            r[idx] = 1.0
            rows.append(r)
            rhs.append(float(inst.available[k]))
    for z in range(Z):                       # charger hours
        idx = [p for p, (k, zz) in enumerate(pairs) if zz == z and inst.is_ev[k]]
        if idx:
            r = np.zeros(n)
            for p in idx:
                r[p] = inst.charge_hours[pairs[p][0]]
            rows.append(r)
            rhs.append(float(inst.chargers[z] * inst.charger_window_hours))
    if inst.driver_pool is not None:         # drivers / riders
        r = np.zeros(n)
        r[:P] = 1.0
        rows.append(r)
        rhs.append(float(inst.driver_pool))
    for z in range(Z):                       # coverage: at least min_vehicles in every zone with demand
        if inst.min_vehicles[z] > 0:
            r = np.zeros(n)
            idx = [p for p, (_, zz) in enumerate(pairs) if zz == z]
            r[idx] = -1.0
            rows.append(r)
            rhs.append(-float(inst.min_vehicles[z]))
    eq, beq = [], []
    for s in range(S):                       # demand balance
        for z in range(Z):
            r = np.zeros(n)
            for p, (_, zz) in enumerate(pairs):
                if zz == z:
                    r[iw(s, p)] = 1.0
            r[iu(s, z)] = 1.0
            eq.append(r)
            beq.append(float(D[s, z]))
    lb = np.zeros(n)
    ub = np.full(n, np.inf)
    ub[:P] = pair_upper_bounds(inst, D, pairs)
    if inst.hard_demand:
        ub[P + S * P:] = 0.0
    integer = np.zeros(n, bool)
    integer[:P] = True
    milp = MILP(c, np.array(rows).reshape(-1, n), np.array(rhs), np.array(eq).reshape(-1, n), np.array(beq),
                lb, ub, integer)
    return FleetModel(inst, scen, pairs, milp)


def recourse(inst: FleetInstance, X: np.ndarray, demand: np.ndarray, avail: np.ndarray | None = None) -> dict:
    """Exact second stage for fixed X: per zone, fill demand with the cheapest-per-unit types first.

    Given X the LP decomposes by (zone, scenario) into a continuous knapsack with linear costs, so the greedy
    fill is optimal. `avail` (S, K, Z) replaces X when vehicles are lost to breakdowns or charger downtime.
    """
    D = np.atleast_2d(np.asarray(demand, float))
    S = D.shape[0]
    Xs = np.broadcast_to(np.asarray(X, float), (S, inst.K, inst.Z)) if avail is None else avail.astype(float)
    capv = inst.vehicle_cap()[None, :, :] * Xs
    served = np.zeros((S, inst.K, inst.Z))
    remaining = D.copy()
    for z in range(inst.Z):
        order = [k for k in np.argsort(inst.unit_cost[:, z], kind="stable") if inst.trips[k, z] > 0
                 and (inst.hard_demand or inst.unit_cost[k, z] < inst.penalty)]
        for k in order:
            take = np.minimum(remaining[:, z], capv[:, k, z])
            served[:, k, z] = take
            remaining[:, z] -= take
    var_cost = np.einsum("skz,kz->s", served, inst.unit_cost)
    return {"served": served, "unmet": remaining, "var_cost": var_cost,
            "penalty": remaining.sum(axis=1) * inst.penalty, "capacity": capv}


def plan_cost(inst: FleetInstance, X: np.ndarray, demand: np.ndarray, prob: np.ndarray | None = None,
              avail: np.ndarray | None = None) -> dict:
    """Expected cost breakdown and service metrics of plan X over demand scenarios (with Monte Carlo SE)."""
    D = np.atleast_2d(np.asarray(demand, float))
    S = D.shape[0]
    w = np.full(S, 1.0 / S) if prob is None else np.asarray(prob, float)
    rc = recourse(inst, X, D, avail)
    fixed = float((inst.fixed_cost[:, None] * X).sum())
    total = fixed + rc["var_cost"] + rc["penalty"]
    oper = fixed + rc["var_cost"]
    exp = lambda a: float(np.sum(w * a))  # noqa: E731
    se = float(np.std(total, ddof=1) / math.sqrt(S)) if S > 1 else 0.0
    dem = D.sum(axis=1)
    unmet = rc["unmet"].sum(axis=1)
    cap_total = rc["capacity"].sum(axis=(1, 2))
    return {
        "fixed_cost": fixed, "variable_cost": exp(rc["var_cost"]), "penalty_cost": exp(rc["penalty"]),
        "expected_total_cost": exp(total), "total_cost_se": se, "operating_cost": exp(oper),
        "expected_unmet_units": exp(unmet), "service_level": 1.0 - exp(unmet) / max(exp(dem), 1e-9),
        "prob_any_shortfall": exp((unmet > 0.5).astype(float)),
        "utilization": exp(rc["served"].sum(axis=(1, 2))) / max(exp(cap_total), 1e-9),
        "vehicles": int(np.asarray(X).sum()),
        "ev_vehicles": int(np.asarray(X)[inst.is_ev].sum()),
    }


def validate_plan(inst: FleetInstance, X: np.ndarray) -> list[str]:
    """Independent first-stage feasibility check; returns human-readable violations (empty = feasible)."""
    X = np.asarray(X)
    v = []
    if X.shape != (inst.K, inst.Z):
        return [f"plan shape {X.shape} != ({inst.K}, {inst.Z})"]
    if np.any(np.abs(X - np.round(X)) > 1e-9):
        v.append("non-integer vehicle counts")
    if np.any(X < 0):
        v.append("negative vehicle counts")
    bad = (X > 0) & (inst.trips <= 0)
    for k, z in zip(*np.nonzero(bad), strict=True):
        v.append(f"{inst.types[k]} cannot serve zone {inst.zones[z]} (range/distance/window)")
    for k in range(inst.K):
        if X[k].sum() > inst.available[k]:
            v.append(f"{inst.types[k]}: {int(X[k].sum())} planned > {int(inst.available[k])} available")
    for z in range(inst.Z):
        hours = float((inst.charge_hours * inst.is_ev * X[:, z]).sum())
        lim = inst.chargers[z] * inst.charger_window_hours
        if hours > lim + 1e-9:
            v.append(f"zone {inst.zones[z]}: EV charging {hours:.1f} h > charger capacity {lim:.1f} h")
        if X[:, z].sum() < inst.min_vehicles[z]:
            v.append(f"zone {inst.zones[z]}: coverage {int(X[:, z].sum())} < {int(inst.min_vehicles[z])}")
    if inst.driver_pool is not None and X.sum() > inst.driver_pool:
        v.append(f"drivers: {int(X.sum())} planned > pool {inst.driver_pool}")
    return v


def plan_slack(inst: FleetInstance, X: np.ndarray, demand_p50: np.ndarray, demand_p90: np.ndarray) -> dict:
    """Constraint slack of plan X (positive = room left)."""
    cap = (inst.vehicle_cap() * X).sum(axis=0)
    return {
        "availability": {t: int(inst.available[k] - X[k].sum()) for k, t in enumerate(inst.types)},
        "charger_hours": {z: float(inst.chargers[i] * inst.charger_window_hours
                                   - (inst.charge_hours * inst.is_ev * X[:, i]).sum())
                          for i, z in enumerate(inst.zones)},
        "drivers": None if inst.driver_pool is None else int(inst.driver_pool - X.sum()),
        "capacity_minus_p50": {z: float(cap[i] - demand_p50[i]) for i, z in enumerate(inst.zones)},
        "capacity_minus_p90": {z: float(cap[i] - demand_p90[i]) for i, z in enumerate(inst.zones)},
    }


def full_vector(model: FleetModel, X: np.ndarray) -> np.ndarray:
    """MILP variable vector for plan X with the exact recourse filled in."""
    inst, P, S, Z = model.inst, model.P, model.S, model.inst.Z
    rc = recourse(inst, X, model.scen.demand)
    x = np.zeros(model.milp.c.size)
    for p, (k, z) in enumerate(model.pairs):
        x[p] = X[k, z]
        x[P + np.arange(S) * P + p] = rc["served"][:, k, z]
    x[P + S * P:] = rc["unmet"].reshape(-1)
    return x


def _repair(inst: FleetInstance, X: np.ndarray) -> np.ndarray:
    """Reduce over-limit groups and add cheapest coverage vehicles so first-stage limits hold."""
    X = X.copy()
    for k in range(inst.K):
        while X[k].sum() > inst.available[k]:
            z = int(np.argmax(X[k]))
            X[k, z] -= 1
    for z in range(inst.Z):
        lim = inst.chargers[z] * inst.charger_window_hours
        while (inst.charge_hours * inst.is_ev * X[:, z]).sum() > lim + 1e-9:
            ks = [k for k in range(inst.K) if inst.is_ev[k] and X[k, z] > 0]
            X[max(ks, key=lambda k: inst.charge_hours[k]), z] -= 1
    if inst.driver_pool is not None:
        while X.sum() > inst.driver_pool:
            k, z = np.unravel_index(int(np.argmax(X)), X.shape)
            X[k, z] -= 1
    for z in range(inst.Z):
        while X[:, z].sum() < inst.min_vehicles[z]:
            ks = [k for k in range(inst.K) if inst.trips[k, z] > 0 and X[k].sum() < inst.available[k]]
            if not ks:
                break
            X[min(ks, key=lambda k: inst.fixed_cost[k]), z] += 1
    return X


def make_heuristic(model: FleetModel):
    """Rounding heuristic for B&B: try ceil/round/floor of the LP plan, repair, add exact recourse."""
    inst = model.inst

    def heur(x_lp: np.ndarray):
        best = None
        for f in (np.ceil, np.round, np.floor):
            X = np.zeros((inst.K, inst.Z), int)
            for p, (k, z) in enumerate(model.pairs):
                X[k, z] = int(f(x_lp[p] - 1e-7)) if f is np.ceil else int(f(x_lp[p]))
            X = _repair(inst, X)
            if validate_plan(inst, X):
                continue
            xv = full_vector(model, X)
            obj = float(model.milp.c @ xv)
            if best is None or obj < best[1]:
                best = (xv, obj)
        return best

    return heur


def greedy_allocation(inst: FleetInstance, target: np.ndarray) -> np.ndarray:
    """Baseline: largest zones first, add the vehicle with the lowest effective cost per unit until each
    zone's target demand is covered or limits bind. Ignores uncertainty and interactions."""
    X = np.zeros((inst.K, inst.Z), int)
    cap = inst.vehicle_cap()
    left = np.asarray(target, float).copy()

    def room(k: int, z: int) -> bool:
        if inst.trips[k, z] <= 0 or X[k].sum() >= inst.available[k]:
            return False
        if inst.driver_pool is not None and X.sum() >= inst.driver_pool:
            return False
        if inst.is_ev[k]:
            used = (inst.charge_hours * inst.is_ev * X[:, z]).sum()
            return used + inst.charge_hours[k] <= inst.chargers[z] * inst.charger_window_hours + 1e-9
        return True

    for z in range(inst.Z):                      # route coverage first: cheapest allowed vehicle per zone
        while X[:, z].sum() < inst.min_vehicles[z]:
            cands = [k for k in range(inst.K) if room(k, z)]
            if not cands:
                break
            k = min(cands, key=lambda k: inst.fixed_cost[k] + inst.unit_cost[k, z] * cap[k, z])
            X[k, z] += 1
            left[z] -= cap[k, z]
    for z in np.argsort(-left, kind="stable"):
        while left[z] > 1e-9:
            cands = [k for k in range(inst.K) if room(k, z)]
            if not cands:
                break
            eff = [(inst.fixed_cost[k] + inst.unit_cost[k, z] * min(cap[k, z], max(left[z], 1.0)))
                   / min(cap[k, z], max(left[z], 1.0)) for k in cands]
            k = cands[int(np.argmin(eff))]
            X[k, z] += 1
            left[z] -= cap[k, z]
    return X


def brute_force(inst: FleetInstance, scen: ScenarioSet, max_combos: int = 200000) -> tuple[np.ndarray, float]:
    """Exact optimum by enumerating every integer plan within valid bounds (tiny instances only)."""
    pairs = allowed_pairs(inst)
    ub = pair_upper_bounds(inst, scen.demand, pairs).astype(int)
    n = int(np.prod(ub + 1, dtype=float))
    if n > max_combos:
        raise ValueError(f"brute force would enumerate {n} plans (> {max_combos})")
    best, best_obj = None, math.inf
    for combo in itertools.product(*[range(u + 1) for u in ub]):
        X = np.zeros((inst.K, inst.Z), int)
        for (k, z), v in zip(pairs, combo, strict=True):
            X[k, z] = v
        if validate_plan(inst, X):
            continue
        res = plan_cost(inst, X, scen.demand, scen.prob)
        if inst.hard_demand and res["expected_unmet_units"] > 1e-9:
            continue
        if res["expected_total_cost"] < best_obj - 1e-9:
            best, best_obj = X, res["expected_total_cost"]
    if best is None:
        raise ValueError("no feasible plan exists")
    return best, best_obj


def solve_fleet(inst: FleetInstance, scen: ScenarioSet, time_limit_s: float = 20.0, node_limit: int = 5000,
                mip_gap: float = 1e-4, pivot_rule: str = "dantzig", max_lp_iterations: int = 20000,
                seed_with_greedy: bool = True, method: str = "milp_saa") -> FleetSolution:
    """Build and solve the scenario MILP with branch-and-bound under a time and node limit."""
    model = build_fleet_milp(inst, scen)
    init = None
    if seed_with_greedy:
        Xg = greedy_allocation(inst, scen.demand.max(axis=0))
        if not validate_plan(inst, Xg):
            init = full_vector(model, Xg)
    res = branch_and_bound(model.milp, time_limit_s=time_limit_s, node_limit=node_limit, mip_gap=mip_gap,
                           pivot_rule=pivot_rule, max_lp_iterations=max_lp_iterations,
                           heuristic=make_heuristic(model), initial_incumbent=init)
    X = None if res.x is None else model.to_matrix(res.x)
    return FleetSolution(method, res.status, X, res.objective, res.best_bound, res.gap, res.nodes,
                         res.runtime_s, res.limit_reason, res.incumbent_source, scen.scenario_id, res.log)
