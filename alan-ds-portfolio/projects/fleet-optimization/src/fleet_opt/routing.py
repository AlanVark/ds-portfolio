"""Solomon VRPTW benchmark: parser + data contract, I1 insertion, local search, independent validator.

Distance convention: Euclidean, travel time = distance. "double" keeps full double precision (the convention
of the SINTEF best-known heuristic table, rounded to 2 decimals only for reporting); "trunc1" truncates every
arc to one decimal (the convention used by the exact methods in Solomon's optimal-solution table, e.g.
Kohl et al. 1999). Routes found under one convention are re-scored under the other for comparison.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class SolomonContractError(ValueError):
    """Benchmark instance violates the VRPTW data contract."""


@dataclass(frozen=True)
class VRPTWInstance:
    name: str
    capacity: float
    n_vehicles: int
    x: np.ndarray
    y: np.ndarray
    demand: np.ndarray
    ready: np.ndarray
    due: np.ndarray
    service: np.ndarray

    @property
    def n_customers(self) -> int:
        return len(self.x) - 1


def distance_matrix(inst: VRPTWInstance, convention: str = "double") -> np.ndarray:
    """Euclidean distance matrix (node 0 = depot) under the given convention."""
    d = np.hypot(inst.x[:, None] - inst.x[None, :], inst.y[:, None] - inst.y[None, :])
    if convention == "trunc1":
        return np.floor(d * 10.0 + 1e-9) / 10.0
    if convention != "double":
        raise ValueError(f"unknown distance convention {convention!r}")
    return d


def parse_solomon(obj: dict, name: str) -> VRPTWInstance:
    """Parse the JSON layout {vehicle: {number, capacity}, customers: [...]} and enforce the contract."""
    try:
        veh = obj["vehicle"]
        cust = sorted(obj["customers"], key=lambda c: c["id"])
        cols = {k: np.array([float(c[k]) for c in cust]) for k in
                ("id", "x", "y", "demand", "ready_time", "due_time", "service_time")}
        cap, nveh = float(veh["capacity"]), int(veh["number"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SolomonContractError(f"{name}: malformed instance ({exc})") from exc
    inst = VRPTWInstance(name, cap, nveh, cols["x"], cols["y"], cols["demand"], cols["ready_time"],
                         cols["due_time"], cols["service_time"])
    issues = contract_issues(inst, cols["id"])
    if issues:
        raise SolomonContractError(f"{name}: " + "; ".join(issues[:5]))
    return inst


def load_solomon(path: str | Path) -> VRPTWInstance:
    p = Path(path)
    with open(p, encoding="utf-8") as fh:
        return parse_solomon(json.load(fh), p.stem)


def contract_issues(inst: VRPTWInstance, ids: np.ndarray | None = None) -> list[str]:
    """Data contract: unique contiguous ids with depot 0, demand <= capacity, every customer reachable."""
    out = []
    n = len(inst.x)
    if ids is not None:
        if len(set(ids.tolist())) != len(ids):
            out.append("customer ids are not unique")
        elif not np.array_equal(np.sort(ids), np.arange(n)):
            out.append("ids must be 0..n with 0 = depot")
    if n < 2:
        out.append("no customers")
        return out
    if inst.demand[0] != 0:
        out.append("depot demand must be 0")
    if inst.capacity <= 0 or inst.n_vehicles < 1:
        out.append("vehicle capacity and number must be positive")
    if np.any(inst.demand < 0):
        out.append("negative demand")
    over = np.flatnonzero(inst.demand > inst.capacity)
    if over.size:
        out.append(f"demand > capacity for customers {over[:5].tolist()}")
    if np.any(inst.ready > inst.due):
        out.append(f"ready > due for nodes {np.flatnonzero(inst.ready > inst.due)[:5].tolist()}")
    d = distance_matrix(inst)
    start = np.maximum(inst.ready, d[0])
    late = np.flatnonzero((start[1:] > inst.due[1:] + 1e-9)
                          | (start[1:] + inst.service[1:] + d[1:, 0] > inst.due[0] + 1e-9)) + 1
    if late.size:
        out.append(f"customers unreachable from the depot within their window: {late[:5].tolist()}")
    return out


# --------------------------------------------------------------------------- route arithmetic
def route_feasible(route: list[int], inst: VRPTWInstance, D: np.ndarray) -> bool:
    """True if the route (customer ids, depot implicit) respects capacity and all time windows."""
    if inst.demand[route].sum() > inst.capacity + 1e-9:
        return False
    t, prev = 0.0, 0
    for c in route:
        t = max(t + D[prev, c], inst.ready[c])
        if t > inst.due[c] + 1e-9:
            return False
        t += inst.service[c]
        prev = c
    return t + D[prev, 0] <= inst.due[0] + 1e-9


def route_length(route: list[int], D: np.ndarray) -> float:
    if not route:
        return 0.0
    return float(D[0, route[0]] + D[route[:-1], route[1:]].sum() + D[route[-1], 0])


def total_distance(routes: list[list[int]], D: np.ndarray) -> float:
    return float(sum(route_length(r, D) for r in routes))


def _times(route: list[int], inst: VRPTWInstance, D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Service start b and latest feasible start L for nodes [0, *route, 0]."""
    nodes = [0, *route, 0]
    m = len(nodes)
    b = np.zeros(m)
    for i in range(1, m):
        b[i] = max(b[i - 1] + inst.service[nodes[i - 1]] + D[nodes[i - 1], nodes[i]], inst.ready[nodes[i]])
    L = np.zeros(m)
    L[-1] = inst.due[0]
    for i in range(m - 2, -1, -1):
        L[i] = min(inst.due[nodes[i]], L[i + 1] - inst.service[nodes[i]] - D[nodes[i], nodes[i + 1]])
    return b, L


# --------------------------------------------------------------------------- Solomon I1
def solomon_i1(inst: VRPTWInstance, D: np.ndarray, mu: float = 1.0, lam: float = 1.0, alpha1: float = 1.0,
               seed_rule: str = "farthest") -> list[list[int]]:
    """Solomon (1987) I1 sequential insertion. c1 = a1*(d_iu + d_uj - mu*d_ij) + a2*(b_ju - b_j),
    c2 = lam*d_0u - c1; insert the customer with max c2 at its best feasible position."""
    alpha2 = 1.0 - alpha1
    unrouted = list(range(1, inst.n_customers + 1))
    routes: list[list[int]] = []
    while unrouted:
        U = np.array(unrouted)
        key = -D[0, U] if seed_rule == "farthest" else inst.due[U]
        seed = int(U[np.argmin(key)])
        route = [seed]
        unrouted.remove(seed)
        load = inst.demand[seed]
        while unrouted:
            U = np.array(unrouted)
            ok_cap = load + inst.demand[U] <= inst.capacity + 1e-9
            if not ok_cap.any():
                break
            U = U[ok_cap]
            b, L = _times(route, inst, D)
            nodes = [0, *route, 0]
            best_c1 = np.full(U.size, np.inf)
            best_pos = np.zeros(U.size, int)
            for p in range(len(nodes) - 1):
                i, j = nodes[p], nodes[p + 1]
                bu = np.maximum(b[p] + inst.service[i] + D[i, U], inst.ready[U])
                bj = np.maximum(bu + inst.service[U] + D[U, j], inst.ready[j])
                feas = (bu <= inst.due[U] + 1e-9) & (bj <= L[p + 1] + 1e-9)
                c1 = alpha1 * (D[i, U] + D[U, j] - mu * D[i, j]) + alpha2 * (bj - b[p + 1])
                c1 = np.where(feas, c1, np.inf)
                better = c1 < best_c1
                best_c1 = np.where(better, c1, best_c1)
                best_pos = np.where(better, p, best_pos)
            feas_any = np.isfinite(best_c1)
            if not feas_any.any():
                break
            c2 = np.where(feas_any, lam * D[0, U] - best_c1, -np.inf)
            a = int(np.argmax(c2))
            u = int(U[a])
            route.insert(int(best_pos[a]), u)
            unrouted.remove(u)
            load += inst.demand[u]
        routes.append(route)
    return routes


# --------------------------------------------------------------------------- local search
def _try_route_elimination(routes: list[list[int]], inst: VRPTWInstance, D: np.ndarray) -> bool:
    """Empty the route with fewest customers by best feasible insertion of each of them elsewhere."""
    order = sorted(range(len(routes)), key=lambda r: (len(routes[r]), route_length(routes[r], D)))
    for r in order[:3]:
        others = [list(x) for i, x in enumerate(routes) if i != r]
        ok = True
        for c in sorted(routes[r], key=lambda c: inst.due[c] - inst.ready[c]):
            best = None
            for t, rt in enumerate(others):
                if inst.demand[rt].sum() + inst.demand[c] > inst.capacity + 1e-9:
                    continue
                for pos in range(len(rt) + 1):
                    prev = rt[pos - 1] if pos > 0 else 0
                    nxt = rt[pos] if pos < len(rt) else 0
                    delta = D[prev, c] + D[c, nxt] - D[prev, nxt]
                    if best is not None and delta >= best[0]:
                        continue
                    cand = rt[:pos] + [c] + rt[pos:]
                    if route_feasible(cand, inst, D):
                        best = (delta, t, pos)
            if best is None:
                ok = False
                break
            _, t, pos = best
            others[t].insert(pos, c)
        if ok:
            routes[:] = others
            return True
    return False


def _relocate(routes: list[list[int]], inst: VRPTWInstance, D: np.ndarray) -> bool:
    for r1, a in enumerate(routes):
        for i, c in enumerate(a):
            prev = a[i - 1] if i > 0 else 0
            nxt = a[i + 1] if i + 1 < len(a) else 0
            gain = D[prev, c] + D[c, nxt] - D[prev, nxt]
            for r2, b in enumerate(routes):
                if r2 != r1 and inst.demand[b].sum() + inst.demand[c] > inst.capacity + 1e-9:
                    continue
                base = [x for x in b if x != c] if r2 == r1 else b
                for pos in range(len(base) + 1):
                    p = base[pos - 1] if pos > 0 else 0
                    q = base[pos] if pos < len(base) else 0
                    if r2 == r1 and (p == c or q == c):
                        continue
                    add = D[p, c] + D[c, q] - D[p, q]
                    if r2 == r1:
                        new = base[:pos] + [c] + base[pos:]
                        delta = route_length(new, D) - route_length(a, D)
                    else:
                        delta = add - gain
                    if delta < -1e-7:
                        if r2 == r1:
                            if route_feasible(new, inst, D):
                                routes[r1] = new
                                return True
                            continue
                        new_b = base[:pos] + [c] + base[pos:]
                        new_a = a[:i] + a[i + 1:]
                        if route_feasible(new_b, inst, D) and (not new_a or route_feasible(new_a, inst, D)):
                            routes[r2] = new_b
                            routes[r1] = new_a
                            if not new_a:
                                routes.pop(r1)
                            return True
    return False


def _exchange(routes: list[list[int]], inst: VRPTWInstance, D: np.ndarray) -> bool:
    for r1 in range(len(routes)):
        for r2 in range(r1 + 1, len(routes)):
            a, b = routes[r1], routes[r2]
            la, lb = inst.demand[a].sum(), inst.demand[b].sum()
            for i, c in enumerate(a):
                pa = a[i - 1] if i > 0 else 0
                na = a[i + 1] if i + 1 < len(a) else 0
                for j, e in enumerate(b):
                    if la - inst.demand[c] + inst.demand[e] > inst.capacity + 1e-9:
                        continue
                    if lb - inst.demand[e] + inst.demand[c] > inst.capacity + 1e-9:
                        continue
                    pb = b[j - 1] if j > 0 else 0
                    nb = b[j + 1] if j + 1 < len(b) else 0
                    delta = (D[pa, e] + D[e, na] - D[pa, c] - D[c, na]
                             + D[pb, c] + D[c, nb] - D[pb, e] - D[e, nb])
                    if delta < -1e-7:
                        na_ = a[:i] + [e] + a[i + 1:]
                        nb_ = b[:j] + [c] + b[j + 1:]
                        if route_feasible(na_, inst, D) and route_feasible(nb_, inst, D):
                            routes[r1], routes[r2] = na_, nb_
                            return True
    return False


def _two_opt_star(routes: list[list[int]], inst: VRPTWInstance, D: np.ndarray) -> bool:
    for r1 in range(len(routes)):
        for r2 in range(r1 + 1, len(routes)):
            a, b = routes[r1], routes[r2]
            for i in range(len(a) + 1):
                pa = a[i - 1] if i > 0 else 0
                qa = a[i] if i < len(a) else 0
                for j in range(len(b) + 1):
                    pb = b[j - 1] if j > 0 else 0
                    qb = b[j] if j < len(b) else 0
                    delta = D[pa, qb] + D[pb, qa] - D[pa, qa] - D[pb, qb]
                    if delta < -1e-7:
                        na_, nb_ = a[:i] + b[j:], b[:j] + a[i:]
                        if (inst.demand[na_].sum() <= inst.capacity + 1e-9
                                and inst.demand[nb_].sum() <= inst.capacity + 1e-9
                                and route_feasible(na_, inst, D) and route_feasible(nb_, inst, D)):
                            routes[r1], routes[r2] = na_, nb_
                            routes[:] = [r for r in routes if r]
                            return True
    return False


def local_search(routes: list[list[int]], inst: VRPTWInstance, D: np.ndarray, time_limit_s: float = 10.0,
                 clock=time.perf_counter) -> tuple[list[list[int]], dict]:
    """Hierarchical descent: route elimination first (fewer vehicles), then relocate / 2-opt* / exchange
    until no improving feasible move exists or the time limit is reached."""
    routes = [list(r) for r in routes if r]
    t0 = clock()
    moves = {"route_elimination": 0, "relocate": 0, "two_opt_star": 0, "exchange": 0}
    while clock() - t0 < time_limit_s:
        if _try_route_elimination(routes, inst, D):
            moves["route_elimination"] += 1
            continue
        improved = False
        for name, op in (("relocate", _relocate), ("two_opt_star", _two_opt_star), ("exchange", _exchange)):
            while clock() - t0 < time_limit_s and op(routes, inst, D):
                moves[name] += 1
                improved = True
        if not improved:
            break
    moves["timed_out"] = clock() - t0 >= time_limit_s
    return routes, moves


def _reinsert(routes: list[list[int]], custs: list[int], inst: VRPTWInstance, D: np.ndarray) -> None:
    """Cheapest feasible insertion of each customer; opens a new route when nothing fits."""
    for c in custs:
        best = None
        for t, rt in enumerate(routes):
            if inst.demand[rt].sum() + inst.demand[c] > inst.capacity + 1e-9:
                continue
            for pos in range(len(rt) + 1):
                prev = rt[pos - 1] if pos > 0 else 0
                nxt = rt[pos] if pos < len(rt) else 0
                delta = D[prev, c] + D[c, nxt] - D[prev, nxt]
                if (best is None or delta < best[0]) and route_feasible(rt[:pos] + [c] + rt[pos:], inst, D):
                    best = (delta, t, pos)
        if best is None:
            routes.append([c])
        else:
            routes[best[1]].insert(best[2], c)


def ruin_and_recreate(routes: list[list[int]], inst: VRPTWInstance, D: np.ndarray, time_limit_s: float,
                      seed: int = 0, remove_frac: float = 0.12, max_iterations: int = 300,
                      clock=time.perf_counter) -> tuple[list, int, int]:
    """Iterated local search: remove a cluster of related customers (seed + nearest neighbours), reinsert
    them greedily, run local search, keep the result only if it is better (vehicles, then distance)."""
    rng = np.random.default_rng(seed)
    best = [list(r) for r in routes]
    best_key = (len(best), total_distance(best, D))
    t0 = clock()
    accepted = 0
    n = inst.n_customers
    k = max(2, int(round(remove_frac * n)))
    it = 0
    while it < max_iterations and clock() - t0 < time_limit_s:
        it += 1
        centre = int(rng.integers(1, n + 1))
        near = np.argsort(D[centre, 1:])[:k] + 1
        removed = set(int(c) for c in near)
        cand = [[c for c in r if c not in removed] for r in best]
        cand = [r for r in cand if r]
        order = list(removed)
        rng.shuffle(order)
        _reinsert(cand, order, inst, D)
        cand, _ = local_search(cand, inst, D, 5.0)
        key = (len(cand), total_distance(cand, D))
        if better(key, best_key):
            best, best_key = cand, key
            accepted += 1
    return best, accepted, it


def better(a: tuple[int, float], b: tuple[int, float]) -> bool:
    """Hierarchical objective: fewer vehicles, then shorter distance."""
    return a[0] < b[0] or (a[0] == b[0] and a[1] < b[1] - 1e-9)


def solve_vrptw(inst: VRPTWInstance, convention: str = "double", lambdas=(1.0, 2.0), alpha1s=(1.0, 0.5, 0.0),
                n_ls_starts: int = 3, time_limit_s: float = 60.0, seed: int = 0,
                rr_iterations: int = 300) -> dict:
    """Multi-start I1 (parameter grid x seed rule), local search on the best starts, then ruin-and-recreate
    on the best solution for the remaining time budget."""
    D = distance_matrix(inst, convention)
    t0 = time.perf_counter()
    starts = []
    for lam in lambdas:
        for a1 in alpha1s:
            for rule in ("farthest", "earliest_due"):
                r = solomon_i1(inst, D, 1.0, lam, a1, rule)
                params = {"lambda": lam, "alpha1": a1, "seed": rule}
                starts.append(((len(r), total_distance(r, D)), r, params))
    starts.sort(key=lambda s: s[0])
    i1_time = time.perf_counter() - t0
    best_i1 = starts[0]
    best_key, best_routes, best_moves = None, best_i1[1], {}
    per = 0.5 * time_limit_s / max(1, min(n_ls_starts, len(starts)))
    for _, r, _ in starts[:n_ls_starts]:
        rr, moves = local_search(r, inst, D, per)
        key = (len(rr), total_distance(rr, D))
        if best_key is None or better(key, best_key):
            best_key, best_routes, best_moves = key, rr, moves
    ls_routes = [list(r) for r in best_routes]
    left = time_limit_s - (time.perf_counter() - t0)
    accepted = iters = 0
    if left > 0 and rr_iterations > 0:
        best_routes, accepted, iters = ruin_and_recreate(best_routes, inst, D, left, seed=seed,
                                                         max_iterations=rr_iterations)
    best_moves = {**best_moves, "ruin_recreate_iterations": iters, "ruin_recreate_accepted": accepted}
    return {"routes_i1": best_i1[1], "i1_params": best_i1[2], "routes_ls": ls_routes, "routes": best_routes,
            "moves": best_moves, "runtime_s": time.perf_counter() - t0, "i1_runtime_s": i1_time}


# --------------------------------------------------------------------------- independent validator
def validate_solution(inst: VRPTWInstance, routes: list[list[int]], convention: str = "double",
                      claimed_distance: float | None = None, tol: float = 1e-6) -> dict:
    """Re-check a solution from scratch (does not reuse the search code's feasibility routine)."""
    viol = []
    n = inst.n_customers
    seen: dict[int, int] = {}
    for r_i, r in enumerate(routes):
        for c in r:
            if not isinstance(c, (int, np.integer)) or c < 1 or c > n:
                viol.append(f"route {r_i}: invalid node {c!r}")
                continue
            seen[int(c)] = seen.get(int(c), 0) + 1
    missing = sorted(set(range(1, n + 1)) - set(seen))
    dups = sorted(c for c, k in seen.items() if k > 1)
    if missing:
        viol.append(f"customers not visited: {missing[:10]}")
    if dups:
        viol.append(f"customers visited more than once: {dups[:10]}")
    used = [r for r in routes if r]
    if len(used) > inst.n_vehicles:
        viol.append(f"{len(used)} routes > {inst.n_vehicles} vehicles available")
    total = 0.0
    for r_i, r in enumerate(used):
        if any(not isinstance(c, (int, np.integer)) or c < 1 or c > n for c in r):
            continue
        load = sum(float(inst.demand[c]) for c in r)
        if load > inst.capacity + tol:
            viol.append(f"route {r_i}: load {load:g} > capacity {inst.capacity:g}")
        clock, here = 0.0, 0
        for c in [*r, 0]:
            dx, dy = inst.x[c] - inst.x[here], inst.y[c] - inst.y[here]
            dist = math.sqrt(dx * dx + dy * dy)
            if convention == "trunc1":
                dist = math.floor(dist * 10 + 1e-9) / 10
            total += dist
            clock += dist
            if c == 0:
                if clock > inst.due[0] + tol:
                    viol.append(f"route {r_i}: returns to depot at {clock:.2f} > {inst.due[0]:g}")
                break
            clock = max(clock, float(inst.ready[c]))
            if clock > inst.due[c] + tol:
                viol.append(f"route {r_i}: customer {c} served at {clock:.2f} > due {inst.due[c]:g}")
            clock += float(inst.service[c])
            here = c
    if claimed_distance is not None and abs(claimed_distance - total) > 1e-6 * max(1.0, total):
        viol.append(f"claimed distance {claimed_distance:.4f} != recomputed {total:.4f}")
    return {"feasible": not viol, "violations": viol, "n_vehicles": len(used), "distance": total}


# --------------------------------------------------------------------------- literature reference values
# Verified 2026-12-05. "optimal": Solomon's optimal-solution tables (web.cba.neu.edu/~msolomon,
# archived copy): exact methods, distance minimisation, arcs truncated to 1 decimal;
# KDMSS = Kohl, Desrosiers, Madsen, Solomon & Soumis (1999).
# "best_known": SINTEF TOP table (hierarchical: vehicles then distance, double precision);
# RT = Rochat & Taillard (1995), H = Homberger (2000).
BEST_KNOWN = {
    "solomon25_C101": {"vehicles": 3, "distance": 191.3, "convention": "trunc1", "kind": "optimal",
                       "source": "Solomon optimal table (KDMSS)"},
    "solomon25_R101": {"vehicles": 8, "distance": 617.1, "convention": "trunc1", "kind": "optimal",
                       "source": "Solomon optimal table (KDMSS)"},
    "solomon25_RC101": {"vehicles": 4, "distance": 461.1, "convention": "trunc1", "kind": "optimal",
                        "source": "Solomon optimal table (KDMSS)"},
    "solomon100_C101": {"vehicles": 10, "distance": 828.94, "convention": "double", "kind": "best_known",
                        "source": "SINTEF TOP (RT)", "optimal_trunc1": 827.3, "optimal_vehicles": 10},
    "solomon100_R101": {"vehicles": 19, "distance": 1650.80, "convention": "double", "kind": "best_known",
                        "source": "SINTEF TOP (H)", "optimal_trunc1": 1637.7, "optimal_vehicles": 20},
}


def benchmark_row(name: str, inst: VRPTWInstance, sol: dict) -> dict:
    """Compare a solution with the literature value under the matching distance convention."""
    ref = BEST_KNOWN.get(name)
    v_double = validate_solution(inst, sol["routes"], "double")
    v_trunc = validate_solution(inst, sol["routes"], "trunc1")
    i1 = validate_solution(inst, sol["routes_i1"], "double")
    ls = validate_solution(inst, sol.get("routes_ls", sol["routes"]), "double")
    row = {"instance": name, "customers": inst.n_customers, "i1_vehicles": i1["n_vehicles"],
           "i1_distance": round(i1["distance"], 2), "ls_vehicles": ls["n_vehicles"],
           "ls_distance": round(ls["distance"], 2), "vehicles": v_double["n_vehicles"],
           "distance_double": round(v_double["distance"], 2),
           "distance_trunc1": round(v_trunc["distance"], 1),
           "feasible_double": v_double["feasible"], "feasible_trunc1": v_trunc["feasible"],
           "runtime_s": round(sol["runtime_s"], 2)}
    if ref:
        ours = row["distance_trunc1"] if ref["convention"] == "trunc1" else row["distance_double"]
        row.update({"ref_vehicles": ref["vehicles"], "ref_distance": ref["distance"],
                    "ref_convention": ref["convention"], "ref_kind": ref["kind"], "ref_source": ref["source"],
                    "gap_pct": round(100 * (ours - ref["distance"]) / ref["distance"], 2),
                    "vehicle_diff": v_double["n_vehicles"] - ref["vehicles"]})
        # distance-minimising optima bound every feasible solution; hierarchical best-known values are only
        # comparable on distance when the vehicle count matches
        row["comparable"] = bool(ref["kind"] == "optimal" or row["vehicle_diff"] == 0)
        if "optimal_trunc1" in ref:
            row["gap_vs_optimal_trunc1_pct"] = round(
                100 * (row["distance_trunc1"] - ref["optimal_trunc1"]) / ref["optimal_trunc1"], 2)
    return row
