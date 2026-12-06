"""Production planning service: input schema -> cleaning -> scenarios -> solver (time limit) -> validator ->
recommendation + alternatives. Never labels a timed-out or heuristic plan as optimal; dispatch needs
human approval."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import Config
from .data import (
    InfeasibleInputError,
    build_instance,
    clean_vehicle_types,
    clean_zones,
    feasibility_issues,
    validate_tables,
)
from .fleet_model import FleetSolution, greedy_allocation, plan_cost, plan_slack, solve_fleet, validate_plan
from .scenarios import demand_scenarios
from .stochastic import solve_benders

log = logging.getLogger("fleet_opt")

APPROVAL_NOTE = ("Recommendation only. A planner must review the plan, the assumptions and the solver status "
                 "and approve it before any vehicle is booked or dispatched; this service never dispatches.")


def plan_table(inst, X: np.ndarray) -> list[dict]:
    """Non-zero allocations as rows."""
    return [{"vehicle_type": inst.types[k], "zone": inst.zones[z], "vehicles": int(X[k, z])}
            for k in range(inst.K) for z in range(inst.Z) if X[k, z] > 0]


def assumptions(cfg: Config) -> list[str]:
    m, s = cfg.model, cfg.scenarios
    return [
        "Demand per zone is lognormal, fitted to the given P50 and P90; zones share one network factor "
        f"(correlation {s.correlation}).",
        f"Unmet units cost {m.penalty_per_unit:g} $/unit (re-delivery / service credit proxy)"
        if m.demand_mode == "penalty" else "Hard demand: every scenario must be fully served.",
        "Vehicles run full-load trip-equivalents; trips/day are limited by shift length, the zone delivery "
        "window and (for EVs) range on one overnight charge.",
        f"Each EV needs its charge_hours on a zone charger within a {m.charger_window_hours:g} h "
        "overnight window.",
        f"Driver pool: {m.driver_pool}; at least {m.min_vehicles_per_zone} vehicle(s) in every zone "
        "with demand.",
        "Costs and parameters are illustrative inputs, not measured operating data.",
    ]


def classify(primary: FleetSolution | None, inst, fallback_X: np.ndarray | None, demand: np.ndarray,
             max_gap: float) -> tuple[str, np.ndarray, list[str]]:
    """Pick the plan to recommend and its status label. Only a validated OPTIMAL solve is called optimal."""
    notes: list[str] = []

    def ok(X: np.ndarray | None) -> bool:
        if X is None or validate_plan(inst, X):
            return False
        if inst.hard_demand and plan_cost(inst, X, demand)["expected_unmet_units"] > 1e-9:
            return False
        return True

    if primary is not None and primary.X is not None and ok(primary.X):
        if primary.status == "OPTIMAL":
            return "OPTIMAL", primary.X, notes
        if primary.status == "FEASIBLE_TIMEOUT":
            gap = primary.gap if primary.gap is not None else float("inf")
            notes.append(f"solver stopped at a limit ({primary.limit_reason}); best plan is feasible but not "
                         f"proven optimal (gap {gap:.2%})")
            if gap > max_gap:
                notes.append(f"gap above the {max_gap:.0%} review threshold: treat as a draft")
            return "FEASIBLE_TIMEOUT", primary.X, notes
    elif primary is not None and primary.X is not None:
        why = "; ".join(validate_plan(inst, primary.X)) or "hard demand not met"
        notes.append(f"solver plan failed independent validation and was discarded: {why}")
    if ok(fallback_X):
        notes.append("no validated solver plan available; returning the validated greedy fallback "
                     "(heuristic, not optimal)")
        return "FALLBACK_HEURISTIC", fallback_X, notes
    raise InfeasibleInputError(["no validated feasible plan: solver found none and the greedy fallback "
                                "violates a hard constraint"])


def recommend(vehicles: pd.DataFrame, zones: pd.DataFrame, cfg: Config, time_limit_s: float | None = None,
              solver: str = "auto") -> dict:
    """End-to-end recommendation for one planning day. Raises DataContractError / InfeasibleInputError."""
    v, vlog = clean_vehicle_types(vehicles)
    z, zlog = clean_zones(zones)
    warnings = validate_tables(v, z)
    inst = build_instance(v, z, cfg.model)
    reasons = feasibility_issues(inst)
    if reasons:
        raise InfeasibleInputError(reasons)
    sc, sv = cfg.scenarios, cfg.solver
    tl = sv.time_limit_s if time_limit_s is None else time_limit_s
    use_benders = solver == "benders" or (solver == "auto" and not inst.hard_demand)
    n_in = sc.n_in_sample if use_benders else sc.n_extensive
    ins = demand_scenarios(inst.p50, inst.p90, n_in, sc.correlation, sc.seed, sampling="lhs")
    if use_benders:
        primary = solve_benders(inst, ins, time_limit_s=tl, mip_gap=sv.mip_gap, node_limit=sv.node_limit,
                                pivot_rule=sv.pivot_rule)
    else:
        primary = solve_fleet(inst, ins, time_limit_s=tl, node_limit=sv.node_limit, mip_gap=sv.mip_gap,
                              pivot_rule=sv.pivot_rule, max_lp_iterations=sv.max_lp_iterations,
                              seed_with_greedy=sv.seed_with_greedy)
    fallback = greedy_allocation(inst, inst.p90)
    status, X, notes = classify(primary, inst, fallback, ins.demand, cfg.decision.max_gap_for_recommendation)
    test = demand_scenarios(inst.p50, inst.p90, min(sc.n_out_of_sample, 20000), sc.correlation, sc.seed + 1)
    ev = plan_cost(inst, X, test.demand)
    alternatives = {}
    for name, alt in (("greedy_p90", fallback), ("greedy_p50", greedy_allocation(inst, inst.p50))):
        if not validate_plan(inst, alt):
            alternatives[name] = {"plan": plan_table(inst, alt),
                                  "evaluation": plan_cost(inst, alt, test.demand),
                                  "label": "heuristic alternative (validated, not optimal)"}
    return {
        "status": status,
        "is_optimal": status == "OPTIMAL",
        "label": {"OPTIMAL": "optimal for the scenario model (within mip_gap)",
                  "FEASIBLE_TIMEOUT": "feasible, NOT proven optimal (solver limit reached)",
                  "FALLBACK_HEURISTIC": "fallback heuristic, NOT optimal"}[status],
        "solver": {"method": primary.method if primary else None,
                   "status": primary.status if primary else None,
                   "objective_in_sample": primary.objective if primary else None,
                   "best_bound": primary.best_bound if primary else None,
                   "gap": primary.gap if primary else None,
                   "iterations_or_nodes": primary.nodes if primary else 0,
                   "runtime_s": primary.runtime_s if primary else 0.0,
                   "limit_reason": primary.limit_reason if primary else None, "time_limit_s": tl},
        "solver_log": primary.log if primary else [],
        "scenario_id": ins.scenario_id,
        "evaluation_scenario_id": test.scenario_id,
        "plan": plan_table(inst, X),
        "plan_matrix": {"types": inst.types, "zones": inst.zones, "X": X.tolist()},
        "objective_breakdown": ev,
        "constraint_slack": plan_slack(inst, X, inst.p50, inst.p90),
        "validation": {"violations": validate_plan(inst, X)},
        "assumptions": assumptions(cfg),
        "notes": notes,
        "warnings": warnings,
        "cleaning_log": vlog + zlog,
        "alternatives": alternatives,
        "approval": {"required": True, "note": APPROVAL_NOTE},
    }
