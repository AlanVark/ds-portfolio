"""Optional cross-check adapters to reference solvers (installed only in CI via the `dev` extra)."""
from __future__ import annotations

import numpy as np

from .bnb import MILP


def scipy_milp(milp: MILP) -> tuple[str, np.ndarray | None, float | None]:
    """Solve the same MILP with scipy.optimize.milp (HiGHS). Returns (status, x, objective)."""
    from scipy.optimize import Bounds, LinearConstraint, milp as _milp

    cons = []
    if milp.A_ub.size:
        cons.append(LinearConstraint(milp.A_ub, -np.inf, milp.b_ub))
    if milp.A_eq.size:
        cons.append(LinearConstraint(milp.A_eq, milp.b_eq, milp.b_eq))
    res = _milp(milp.c, constraints=cons, integrality=milp.integer.astype(int),
                bounds=Bounds(milp.lb, milp.ub))
    status = {0: "OPTIMAL", 2: "INFEASIBLE", 3: "UNBOUNDED"}.get(res.status, f"SCIPY_{res.status}")
    return status, res.x, (None if res.x is None else float(res.fun))


def scipy_linprog(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None) -> tuple[str, float | None]:
    """Solve an LP with scipy.optimize.linprog (HiGHS). Returns (status, objective)."""
    from scipy.optimize import linprog

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    status = {0: "OPTIMAL", 2: "INFEASIBLE", 3: "UNBOUNDED"}.get(res.status, f"SCIPY_{res.status}")
    return status, (float(res.fun) if res.status == 0 else None)
