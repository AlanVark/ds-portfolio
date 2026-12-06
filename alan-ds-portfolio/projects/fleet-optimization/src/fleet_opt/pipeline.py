"""End-to-end batch job: clean -> contract -> scenarios -> solve/validate -> compare -> stress -> frontier ->
sensitivity -> Solomon routing benchmark -> versioned artifacts (results.json, CSVs, report)."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .analysis import compare_plans, frontier, sensitivity_demand, sensitivity_ev_cost, stress_tests
from .config import Config
from .data import build_instance, clean_vehicle_types, clean_zones, tables_hash, toy_tables
from .fleet_model import brute_force, greedy_allocation, solve_fleet
from .monitoring import plan_alerts
from .routing import benchmark_row, load_solomon, solve_vrptw, validate_solution
from .scenarios import demand_scenarios, quantile_scenario
from .service import recommend
from .stochastic import solve_benders

log = logging.getLogger("fleet_opt")


def _file_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def solomon_files(cfg: Config, solomon_dir: str | Path | None) -> dict[str, Path]:
    """Configured benchmark instances that exist under `solomon_dir`."""
    if solomon_dir is None:
        return {}
    d = Path(solomon_dir)
    return {n: d / f"{n}.json" for n in cfg.routing.instances if (d / f"{n}.json").exists()}


def run_id_for(vehicles: pd.DataFrame, zones: pd.DataFrame, cfg: Config, files: dict[str, Path]) -> str:
    h = hashlib.sha256()
    h.update(tables_hash(vehicles, zones).encode())
    for n in sorted(files):
        h.update(n.encode())
        h.update(_file_hash(files[n]).encode())
    h.update(json.dumps(cfg.model_dump(mode="json"), sort_keys=True).encode())
    h.update(__version__.encode())
    return h.hexdigest()[:12]


def toy_proof(cfg: Config) -> dict:
    """B&B (extensive form), Benders and brute-force enumeration on a tiny instance must agree."""
    v, z = toy_tables()
    inst = build_instance(v, z, cfg.model)
    sc = demand_scenarios(inst.p50, inst.p90, 4, cfg.scenarios.correlation, 1, sampling="lhs")
    X_bf, obj_bf = brute_force(inst, sc)
    bb = solve_fleet(inst, sc, time_limit_s=30, mip_gap=0.0, seed_with_greedy=False)
    bd = solve_benders(inst, sc, time_limit_s=30, mip_gap=1e-9)
    return {"brute_force_objective": obj_bf, "bnb_status": bb.status, "bnb_objective": bb.objective,
            "bnb_nodes": bb.nodes, "benders_status": bd.status, "benders_objective": bd.objective,
            "match": bool(bb.X is not None and abs(bb.objective - obj_bf) < 1e-6 * max(1, abs(obj_bf))
                          and abs(bd.objective - obj_bf) < 1e-6 * max(1, abs(obj_bf))),
            "brute_force_plan": X_bf.tolist(), "bnb_plan": None if bb.X is None else bb.X.tolist()}


def routing_benchmark(cfg: Config, files: dict[str, Path]) -> dict:
    rows, routes = [], {}
    rc = cfg.routing
    for name, path in files.items():
        inst = load_solomon(path)
        sol = solve_vrptw(inst, rc.distance_convention, rc.lambdas, rc.alpha1s, rc.n_local_search_starts,
                          rc.time_limit_s, rc.seed, rc.rr_iterations)
        row = benchmark_row(name, inst, sol)
        row["validator"] = validate_solution(inst, sol["routes"], rc.distance_convention)["feasible"]
        rows.append(row)
        routes[name] = {"routes": sol["routes"], "moves": sol["moves"], "i1_params": sol["i1_params"],
                        "xy": np.column_stack([inst.x, inst.y]).tolist()}
        log.info("routing %s: %d vehicles, %.2f distance", name, row["vehicles"], row["distance_double"])
    return {"rows": rows, "routes": routes}


def run(cfg: Config, vehicles: pd.DataFrame, zones: pd.DataFrame, solomon_dir: str | Path | None = None,
        skip_analysis: bool = False) -> dict:
    """Execute the full study. `skip_analysis` drops frontier/sensitivity (used by fast tests)."""
    t_start = time.perf_counter()
    files = solomon_files(cfg, solomon_dir)
    rec = recommend(vehicles, zones, cfg)
    v, _ = clean_vehicle_types(vehicles)
    z, _ = clean_zones(zones)
    inst = build_instance(v, z, cfg.model)
    sc, sv, an = cfg.scenarios, cfg.solver, cfg.analysis
    X = np.array(rec["plan_matrix"]["X"], int)
    ins = demand_scenarios(inst.p50, inst.p90, sc.n_in_sample, sc.correlation, sc.seed, sampling="lhs")
    test = demand_scenarios(inst.p50, inst.p90, sc.n_out_of_sample, sc.correlation, sc.seed + 1)
    ext = demand_scenarios(inst.p50, inst.p90, sc.n_extensive, sc.correlation, sc.seed + 2, sampling="lhs")

    det = {}
    for q in ("p50", "p90"):
        det[q] = solve_benders(inst, quantile_scenario(inst, q), time_limit_s=sv.time_limit_s,
                               mip_gap=sv.mip_gap)
    plans = {"greedy_p50": greedy_allocation(inst, inst.p50), "greedy_p90": greedy_allocation(inst, inst.p90),
             "deterministic_p50": det["p50"].X, "deterministic_p90": det["p90"].X, "stochastic_saa": X}
    plans = {k: p for k, p in plans.items() if p is not None}
    comparison = compare_plans(inst, plans, test, ref="stochastic_saa")

    ext_bb = solve_fleet(inst, ext, time_limit_s=sv.time_limit_s, node_limit=sv.node_limit,
                         mip_gap=sv.mip_gap, pivot_rule=sv.pivot_rule, max_lp_iterations=sv.max_lp_iterations)
    ext_bd = solve_benders(inst, ext, time_limit_s=sv.time_limit_s, mip_gap=sv.mip_gap)
    cross = {"scenarios": sc.n_extensive, "extensive_status": ext_bb.status,
             "extensive_objective": ext_bb.objective, "extensive_gap": ext_bb.gap,
             "extensive_nodes": ext_bb.nodes, "extensive_runtime_s": ext_bb.runtime_s,
             "benders_status": ext_bd.status, "benders_objective": ext_bd.objective,
             "benders_runtime_s": ext_bd.runtime_s,
             "relative_difference": None if ext_bb.objective is None or ext_bd.objective is None
             else abs(ext_bb.objective - ext_bd.objective) / abs(ext_bd.objective)}
    stress = stress_tests(inst, X, test, sc.breakdown_probs, sc.charger_downtime_prob,
                          sc.stress_demand_multiplier, sc.seed + 10)
    out = {"frontier": [], "sens_ev": [], "sens_demand": []}
    if not skip_analysis:
        tl = an.sensitivity_time_limit_s
        out["frontier"] = frontier(inst, ins, test, an.penalty_grid, tl, sv.mip_gap)
        out["sens_ev"] = sensitivity_ev_cost(inst, ins, test, an.ev_fixed_cost_multipliers, tl, sv.mip_gap)
        out["sens_demand"] = sensitivity_demand(inst, sc.n_in_sample, test, an.demand_multipliers,
                                                sc.correlation, sc.seed, tl, sv.mip_gap)
    routing = routing_benchmark(cfg, files)
    alerts = plan_alerts(rec, stress, cfg.decision)
    instance_table = [{"vehicle_type": inst.types[k], "zone": inst.zones[zz],
                       "trips_per_day": int(inst.trips[k, zz]),
                       "trip_km": round(float(inst.trip_km[k, zz]), 1),
                       "trip_hours": round(float(inst.trip_hours[k, zz]), 2),
                       "unit_cost": round(float(inst.unit_cost[k, zz]), 3)}
                      for k in range(inst.K) for zz in range(inst.Z)]
    return {
        "run_id": run_id_for(vehicles, zones, cfg, files),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_version": __version__,
        "config": cfg.model_dump(mode="json"),
        "data": {"vehicle_types": int(len(v)), "zones": int(len(z)), "solomon_instances": sorted(files),
                 "input_hash": tables_hash(vehicles, zones)[:16]},
        "recommendation": rec,
        "comparison": comparison,
        "extensive_vs_benders": cross,
        "toy_proof": toy_proof(cfg),
        "stress": stress,
        "frontier": out["frontier"],
        "sensitivity_ev_cost": out["sens_ev"],
        "sensitivity_demand": out["sens_demand"],
        "routing": routing["rows"],
        "alerts": alerts,
        "instance_parameters": instance_table,
        "scenario_ids": {"in_sample": ins.scenario_id, "test": test.scenario_id,
                         "extensive": ext.scenario_id},
        "runtime_s": time.perf_counter() - t_start,
        "_routes": routing["routes"],
    }


def jsonable(o):
    """json.dump default for numpy scalars/arrays."""
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(str(type(o)))


def write_artifacts(result: dict, out_dir: str | Path) -> Path:
    """Write an immutable run folder and update the LATEST pointer."""
    from .report import write_report  # keep matplotlib off the API path

    run_dir = Path(out_dir) / result["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    routes = result.pop("_routes")
    rec = result["recommendation"]
    pd.DataFrame(rec["plan"]).to_csv(run_dir / "plan.csv", index=False)
    pd.DataFrame(rec["solver_log"]).to_csv(run_dir / "solver_log.csv", index=False)
    pd.DataFrame(rec["cleaning_log"]).to_csv(run_dir / "cleaning_log.csv", index=False)
    pd.DataFrame(result["comparison"]).to_csv(run_dir / "comparison.csv", index=False)
    pd.DataFrame(result["stress"]).to_csv(run_dir / "stress.csv", index=False)
    for key in ("frontier", "sensitivity_ev_cost", "sensitivity_demand", "routing"):
        if result[key]:
            pd.DataFrame(result[key]).drop(columns=["plan"], errors="ignore").to_csv(run_dir / f"{key}.csv",
                                                                                   index=False)
    with open(run_dir / "routes.json", "w", encoding="utf-8") as fh:
        json.dump(routes, fh, default=jsonable)
    with open(run_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, default=jsonable)
    write_report(result, routes, run_dir)
    (Path(out_dir) / "LATEST").write_text(result["run_id"], encoding="utf-8")
    result["_routes"] = routes
    return run_dir
