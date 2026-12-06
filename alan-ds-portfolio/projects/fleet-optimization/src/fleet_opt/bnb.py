"""Best-first branch-and-bound for mixed-integer linear programs on top of the dense simplex.

Status values (never upgrade a limited search to OPTIMAL):
  OPTIMAL              tree exhausted, incumbent within mip_gap of the global bound
  FEASIBLE_TIMEOUT     time or node limit hit; incumbent is feasible, gap reported
  NO_SOLUTION_TIMEOUT  limit hit before any feasible integer solution was found
  INFEASIBLE           tree exhausted without a feasible solution
  UNBOUNDED            LP relaxation unbounded
"""
from __future__ import annotations

import heapq
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .simplex import INFEASIBLE, ITERATION_LIMIT, OPTIMAL, UNBOUNDED, lp_solve

FEASIBLE_TIMEOUT, NO_SOLUTION_TIMEOUT = "FEASIBLE_TIMEOUT", "NO_SOLUTION_TIMEOUT"


@dataclass
class MILP:
    c: np.ndarray
    A_ub: np.ndarray
    b_ub: np.ndarray
    A_eq: np.ndarray
    b_eq: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    integer: np.ndarray  # bool mask


@dataclass
class MILPResult:
    status: str
    x: np.ndarray | None
    objective: float | None
    best_bound: float | None
    gap: float | None
    nodes: int
    lp_iterations: int
    runtime_s: float
    limit_reason: str | None = None
    incumbent_source: str | None = None
    log: list[dict] = field(default_factory=list)

    @property
    def is_optimal(self) -> bool:
        return self.status == OPTIMAL


def max_violation(milp: MILP, x: np.ndarray) -> float:
    """Largest violation of any constraint, bound or integrality requirement (0 = feasible)."""
    v = 0.0
    if milp.A_ub.size:
        v = max(v, float(np.max(milp.A_ub @ x - milp.b_ub, initial=0.0)))
    if milp.A_eq.size:
        v = max(v, float(np.max(np.abs(milp.A_eq @ x - milp.b_eq), initial=0.0)))
    v = max(v, float(np.max(milp.lb - x, initial=0.0)), float(np.max(x - milp.ub, initial=0.0)))
    xi = x[milp.integer]
    if xi.size:
        v = max(v, float(np.max(np.abs(xi - np.round(xi)), initial=0.0)))
    return v


def _bounds(lb: np.ndarray, ub: np.ndarray) -> list[tuple[float, float]]:
    return [(float(a), float(b)) for a, b in zip(lb, ub, strict=True)]


def branch_and_bound(milp: MILP, time_limit_s: float = 10.0, node_limit: int = 10000, mip_gap: float = 1e-6,
                     int_tol: float = 1e-6, feas_tol: float = 1e-6, pivot_rule: str = "dantzig",
                     max_lp_iterations: int = 20000,
                     heuristic: Callable[[np.ndarray], tuple[np.ndarray, float] | None] | None = None,
                     initial_incumbent: np.ndarray | None = None,
                     lazy: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray] | None] | None = None,
                     clock: Callable[[], float] = time.perf_counter) -> MILPResult:
    """Solve a MILP. `heuristic(x_lp)` may return a candidate (x, obj); every candidate is re-checked.

    `lazy(x_int)` (branch-and-cut) may return globally valid rows (A, b) violated by an integral LP solution;
    they are appended to A_ub x <= b_ub and the node is re-solved. Used for Benders optimality cuts.
    """
    t0 = clock()
    inc_x, inc_obj, inc_src = None, math.inf, None
    logs: list[dict] = []

    def offer(x: np.ndarray, src: str) -> None:
        nonlocal inc_x, inc_obj, inc_src
        x = np.where(milp.integer, np.round(x), x)
        if max_violation(milp, x) > feas_tol:
            return
        obj = float(milp.c @ x)
        if obj < inc_obj - 1e-12:
            inc_x, inc_obj, inc_src = x, obj, src

    if initial_incumbent is not None:
        offer(np.asarray(initial_incumbent, float), "initial")

    heap: list[tuple[float, int, np.ndarray, np.ndarray]] = [(-math.inf, 0, milp.lb.copy(), milp.ub.copy())]
    counter, nodes, lp_iters = 1, 0, 0
    lost_bounds: list[float] = []
    limit_reason = None

    def prune_tol() -> float:
        return max(1e-9, mip_gap * abs(inc_obj)) if math.isfinite(inc_obj) else 0.0

    while heap:
        if nodes >= node_limit:
            limit_reason = "node_limit"
            break
        if clock() - t0 > time_limit_s:
            limit_reason = "time_limit"
            break
        parent_bound, _, lb, ub = heapq.heappop(heap)
        if parent_bound >= inc_obj - prune_tol():
            continue
        nodes += 1
        res = lp_solve(milp.c, milp.A_ub, milp.b_ub, milp.A_eq, milp.b_eq, _bounds(lb, ub),
                       pivot_rule=pivot_rule, max_iter=max_lp_iterations)
        lp_iters += res.iterations
        if res.status == INFEASIBLE:
            continue
        if res.status == UNBOUNDED:
            if nodes == 1:
                return MILPResult(UNBOUNDED, None, None, None, None, nodes, lp_iters, clock() - t0)
            lost_bounds.append(-math.inf)
            continue
        if res.status == ITERATION_LIMIT:
            lost_bounds.append(parent_bound)   # subtree not explored: keep its bound, never claim optimal
            continue
        if res.status != OPTIMAL or res.x is None:
            continue
        bound = res.fun
        if nodes == 1:
            logs.append({"node": 1, "event": "root", "bound": bound, "incumbent": inc_obj})
        if bound >= inc_obj - prune_tol():
            continue
        xi = res.x[milp.integer]
        frac = np.abs(xi - np.round(xi))
        if frac.size == 0 or frac.max() <= int_tol:
            if lazy is not None:
                cuts = lazy(np.where(milp.integer, np.round(res.x), res.x))
                if cuts is not None and len(cuts[1]):
                    milp.A_ub = np.vstack([milp.A_ub, cuts[0]])
                    milp.b_ub = np.concatenate([milp.b_ub, cuts[1]])
                    heapq.heappush(heap, (bound, counter, lb, ub))
                    counter += 1
                    logs.append({"node": nodes, "event": "lazy_cuts", "bound": bound, "n_cuts": len(cuts[1])})
                    continue
            before = inc_obj
            offer(res.x, "lp_integral")
            if inc_obj < before:
                logs.append({"node": nodes, "event": "incumbent", "bound": bound, "incumbent": inc_obj})
            continue
        if heuristic is not None and (nodes == 1 or nodes % 10 == 0):
            cand = heuristic(res.x)
            if cand is not None:
                before = inc_obj
                offer(cand[0], "heuristic")
                if inc_obj < before:
                    logs.append({"node": nodes, "event": "heuristic", "bound": bound, "incumbent": inc_obj})
        idx_int = np.flatnonzero(milp.integer)
        j = int(idx_int[np.argmax(frac)])  # most fractional variable
        v = res.x[j]
        ub_down, lb_up = ub.copy(), lb.copy()
        ub_down[j] = math.floor(v)
        lb_up[j] = math.ceil(v)
        heapq.heappush(heap, (bound, counter, lb.copy(), ub_down))
        heapq.heappush(heap, (bound, counter + 1, lb_up, ub.copy()))
        counter += 2

    runtime = clock() - t0
    open_bounds = [h[0] for h in heap] + lost_bounds
    if limit_reason is None and not lost_bounds:
        if inc_x is None:
            return MILPResult(INFEASIBLE, None, None, None, None, nodes, lp_iters, runtime, log=logs)
        return MILPResult(OPTIMAL, inc_x, inc_obj, inc_obj, 0.0, nodes, lp_iters, runtime,
                          incumbent_source=inc_src, log=logs)
    best_bound = min(open_bounds + [inc_obj]) if open_bounds else inc_obj
    if inc_x is None:
        return MILPResult(NO_SOLUTION_TIMEOUT, None, None, best_bound, None, nodes, lp_iters, runtime,
                          limit_reason=limit_reason or "lp_iteration_limit", log=logs)
    gap = (inc_obj - best_bound) / max(1e-9, abs(inc_obj)) if math.isfinite(best_bound) else math.inf
    if gap <= mip_gap and not lost_bounds:
        return MILPResult(OPTIMAL, inc_x, inc_obj, best_bound, max(gap, 0.0), nodes, lp_iters, runtime,
                          incumbent_source=inc_src, log=logs)
    return MILPResult(FEASIBLE_TIMEOUT, inc_x, inc_obj, best_bound, gap, nodes, lp_iters, runtime,
                      limit_reason=limit_reason or "lp_iteration_limit", incumbent_source=inc_src, log=logs)
