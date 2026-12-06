"""Out-of-sample evaluation, stress tests, cost-vs-service frontier and sensitivity analysis."""
from __future__ import annotations

import math

import numpy as np

from .data import FleetInstance
from .fleet_model import plan_cost, recourse
from .scenarios import ScenarioSet, demand_scenarios, sample_disruptions
from .stochastic import solve_benders


def per_scenario_cost(inst: FleetInstance, X: np.ndarray, demand: np.ndarray,
                      avail: np.ndarray | None = None) -> np.ndarray:
    """Total cost (fixed + variable + penalty) of plan X in every scenario."""
    rc = recourse(inst, X, demand, avail)
    return float((inst.fixed_cost[:, None] * X).sum()) + rc["var_cost"] + rc["penalty"]


def compare_plans(inst: FleetInstance, plans: dict[str, np.ndarray], test: ScenarioSet,
                  ref: str) -> list[dict]:
    """Evaluate every plan on the same held-out scenarios; paired differences vs `ref` with Monte Carlo SE."""
    base = per_scenario_cost(inst, plans[ref], test.demand)
    rows = []
    for name, X in plans.items():
        pc = plan_cost(inst, X, test.demand)
        diff = per_scenario_cost(inst, X, test.demand) - base
        n = diff.size
        rows.append({"method": name, **{k: pc[k] for k in (
            "expected_total_cost", "total_cost_se", "fixed_cost", "variable_cost", "penalty_cost",
            "operating_cost", "service_level", "prob_any_shortfall", "expected_unmet_units", "utilization",
            "vehicles", "ev_vehicles")},
            "diff_vs_ref": float(diff.mean()), "diff_vs_ref_se": float(diff.std(ddof=1) / math.sqrt(n))})
    return rows


def stress_tests(inst: FleetInstance, X: np.ndarray, test: ScenarioSet, breakdown_probs: list[float],
                 charger_down_p: float, demand_mult: float, seed: int) -> list[dict]:
    """Service and cost of a FIXED plan under breakdowns, charger downtime and a demand surge."""
    n = test.demand.shape[0]
    cases = [("baseline", 1.0, 0.0, 0.0)]
    cases += [(f"breakdowns {p:.0%}", 1.0, p, 0.0) for p in breakdown_probs]
    cases += [(f"charger downtime {charger_down_p:.0%}", 1.0, 0.0, charger_down_p),
              (f"demand x{demand_mult:g}", demand_mult, 0.0, 0.0),
              (f"combined (x{demand_mult:g}, {max(breakdown_probs, default=0):.0%} breakdowns, "
               f"{charger_down_p:.0%} chargers down)", demand_mult, max(breakdown_probs, default=0.0),
               charger_down_p)]
    rows = []
    for i, (name, mult, bp, cp) in enumerate(cases):
        D = np.round(test.demand * mult)
        avail = sample_disruptions(inst, X, n, bp, cp, seed + i) if (bp > 0 or cp > 0) else None
        pc = plan_cost(inst, X, D, avail=avail)
        rows.append({"case": name, "expected_total_cost": pc["expected_total_cost"],
                     "total_cost_se": pc["total_cost_se"], "service_level": pc["service_level"],
                     "prob_any_shortfall": pc["prob_any_shortfall"],
                     "expected_unmet_units": pc["expected_unmet_units"]})
    return rows


def _pareto(points: list[tuple[float, float]]) -> list[bool]:
    """Non-dominated flags for (cost: lower better, service: higher better)."""
    out = []
    for i, (c, s) in enumerate(points):
        dom = any((c2 <= c and s2 >= s) and (c2 < c or s2 > s) for j, (c2, s2) in enumerate(points) if j != i)
        out.append(not dom)
    return out


def frontier(inst: FleetInstance, insample: ScenarioSet, test: ScenarioSet, penalties: list[float],
             time_limit_s: float, mip_gap: float) -> list[dict]:
    """Cost vs service-level frontier: re-solve with each unmet-unit penalty, score on held-out scenarios."""
    rows = []
    for pen in penalties:
        sol = solve_benders(inst.with_changes(penalty=pen), insample, time_limit_s=time_limit_s,
                            mip_gap=mip_gap)
        if sol.X is None:
            continue
        pc = plan_cost(inst, sol.X, test.demand)
        rows.append({"penalty_per_unit": pen, "status": sol.status, "gap": sol.gap,
                     "operating_cost": pc["operating_cost"], "service_level": pc["service_level"],
                     "prob_any_shortfall": pc["prob_any_shortfall"], "vehicles": pc["vehicles"],
                     "ev_vehicles": pc["ev_vehicles"], "plan": sol.X.tolist()})
    flags = _pareto([(r["operating_cost"], r["service_level"]) for r in rows])
    for r, f in zip(rows, flags, strict=True):
        r["pareto"] = f
    return rows


def sensitivity_ev_cost(inst: FleetInstance, insample: ScenarioSet, test: ScenarioSet, mults: list[float],
                        time_limit_s: float, mip_gap: float) -> list[dict]:
    """Re-optimise with EV fixed cost scaled by each multiplier."""
    rows = []
    for m in mults:
        fc = np.where(inst.is_ev, inst.fixed_cost * m, inst.fixed_cost)
        alt = inst.with_changes(fixed_cost=fc)
        sol = solve_benders(alt, insample, time_limit_s=time_limit_s, mip_gap=mip_gap)
        if sol.X is None:
            continue
        pc = plan_cost(alt, sol.X, test.demand)
        ev_van = np.array([t == "ev_van" for t in inst.types])
        rows.append({"ev_fixed_cost_multiplier": m, "status": sol.status,
                     "expected_total_cost": pc["expected_total_cost"], "service_level": pc["service_level"],
                     "vehicles": pc["vehicles"], "ev_vehicles": pc["ev_vehicles"],
                     "ev_vans": int(sol.X[ev_van].sum())})
    return rows


def sensitivity_demand(inst: FleetInstance, n_in: int, test: ScenarioSet, mults: list[float],
                       correlation: float, seed: int, time_limit_s: float, mip_gap: float) -> list[dict]:
    """Re-plan for scaled demand quantiles; score on equally scaled held-out scenarios."""
    rows = []
    for m in mults:
        ins = demand_scenarios(inst.p50, inst.p90, n_in, correlation, seed, multiplier=m, sampling="lhs")
        sol = solve_benders(inst, ins, time_limit_s=time_limit_s, mip_gap=mip_gap)
        if sol.X is None:
            continue
        D = np.round(test.demand * m)
        pc = plan_cost(inst, sol.X, D)
        rows.append({"demand_multiplier": m, "status": sol.status, "expected_total_cost":
                     pc["expected_total_cost"], "fixed_cost": pc["fixed_cost"], "service_level":
                     pc["service_level"], "vehicles": pc["vehicles"], "ev_vehicles": pc["ev_vehicles"],
                     "plan": sol.X.tolist()})
    return rows
