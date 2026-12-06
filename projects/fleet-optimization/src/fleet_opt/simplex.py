"""Dense two-phase primal simplex (numpy). Bland's rule or Dantzig with automatic Bland anti-cycling.

Solves   min c'x  s.t.  A_ub x <= b_ub,  A_eq x = b_eq,  lo <= x <= hi
Bounds may be infinite; free variables are split, upper bounds become explicit rows. This is a teaching-
grade but tested implementation: it is exact on the small fleet models here, not a replacement for HiGHS.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OPTIMAL, INFEASIBLE, UNBOUNDED, ITERATION_LIMIT = "OPTIMAL", "INFEASIBLE", "UNBOUNDED", "ITERATION_LIMIT"


@dataclass
class LPResult:
    status: str
    x: np.ndarray | None
    fun: float | None
    iterations: int
    pivot_rule_used: str


def _pivot(T: np.ndarray, r: int, c: int) -> None:
    T[r] /= T[r, c]
    col = T[:, c].copy()
    col[r] = 0.0
    T -= np.outer(col, T[r])


def _run_simplex(T: np.ndarray, basis: list[int], n_enter: int, rule: str, max_iter: int,
                 tol: float, it0: int) -> tuple[str, int, str]:
    """Iterate on tableau T (last row = reduced costs, last col = rhs). Columns >= n_enter never enter."""
    it = it0
    degenerate = 0
    while True:
        d = T[-1, :n_enter]
        cand = np.flatnonzero(d < -tol)
        if cand.size == 0:
            return OPTIMAL, it, rule
        if it >= max_iter:
            return ITERATION_LIMIT, it, rule
        if rule == "bland":
            j = int(cand[0])
        else:
            j = int(cand[np.argmin(d[cand])])
        col = T[:-1, j]
        pos = np.flatnonzero(col > tol)
        if pos.size == 0:
            return UNBOUNDED, it, rule
        ratios = T[pos, -1] / col[pos]
        rmin = ratios.min()
        ties = pos[ratios <= rmin + tol * max(1.0, abs(rmin))]
        # Bland leaving rule: among ties pick the smallest basic-variable index
        r = int(min(ties, key=lambda i: basis[i]))
        degenerate = degenerate + 1 if rmin <= tol else 0
        if rule == "dantzig" and degenerate > 50:
            rule = "bland"          # anti-cycling fallback after a long degenerate streak
        _pivot(T, r, j)
        basis[r] = j
        it += 1


def lp_solve(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None, pivot_rule: str = "dantzig",
             max_iter: int = 20000, tol: float = 1e-9) -> LPResult:
    """Solve a linear program with the two-phase simplex method. See module docstring."""
    c = np.asarray(c, float).ravel()
    n = c.size
    A_ub = np.zeros((0, n)) if A_ub is None else np.atleast_2d(np.asarray(A_ub, float))
    b_ub = np.zeros(0) if b_ub is None else np.asarray(b_ub, float).ravel()
    A_eq = np.zeros((0, n)) if A_eq is None else np.atleast_2d(np.asarray(A_eq, float))
    b_eq = np.zeros(0) if b_eq is None else np.asarray(b_eq, float).ravel()
    if bounds is None:
        bounds = [(0.0, np.inf)] * n
    lo = np.array([(-np.inf if b[0] is None else b[0]) for b in bounds], float)
    hi = np.array([(np.inf if b[1] is None else b[1]) for b in bounds], float)
    if np.any(lo > hi + tol):
        return LPResult(INFEASIBLE, None, None, 0, pivot_rule)

    # x = offset + M @ y,  y >= 0
    cols, offset, ub_rows = [], np.zeros(n), []
    for j in range(n):
        if np.isfinite(lo[j]):
            offset[j] = lo[j]
            cols.append((j, 1.0))
            if np.isfinite(hi[j]):
                ub_rows.append((len(cols) - 1, hi[j] - lo[j]))
        elif np.isfinite(hi[j]):
            offset[j] = hi[j]
            cols.append((j, -1.0))
        else:
            cols.append((j, 1.0))
            cols.append((j, -1.0))
    ny = len(cols)
    M = np.zeros((n, ny))
    for t, (j, s) in enumerate(cols):
        M[j, t] = s
    cy = c @ M
    const = float(c @ offset)
    Aub, bub = A_ub @ M, b_ub - A_ub @ offset
    Aeq, beq = A_eq @ M, b_eq - A_eq @ offset
    if ub_rows:
        Ab = np.zeros((len(ub_rows), ny))
        for i, (t, u) in enumerate(ub_rows):
            Ab[i, t] = 1.0
        Aub = np.vstack([Aub, Ab])
        bub = np.concatenate([bub, [u for _, u in ub_rows]])
    m_ub, m_eq = Aub.shape[0], Aeq.shape[0]
    m = m_ub + m_eq
    if m == 0:
        if np.any(cy < -tol):
            return LPResult(UNBOUNDED, None, None, 0, pivot_rule)
        return LPResult(OPTIMAL, offset.copy(), const, 0, pivot_rule)

    # Standard form rows: [Aub | I_slack] y = bub ; [Aeq] y = beq ; sign-normalise rhs >= 0
    A = np.zeros((m, ny + m_ub))
    A[:m_ub, :ny] = Aub
    A[:m_ub, ny:] = np.eye(m_ub)
    A[m_ub:, :ny] = Aeq
    b = np.concatenate([bub, beq])
    neg = b < 0
    A[neg] *= -1
    b[neg] *= -1
    n_struct = ny + m_ub
    basis: list[int] = [-1] * m
    need_art = []
    for i in range(m):
        if i < m_ub and not neg[i]:
            basis[i] = ny + i          # slack is a valid starting basic variable
        else:
            need_art.append(i)
    n_art = len(need_art)
    T = np.zeros((m + 1, n_struct + n_art + 1))
    T[:m, :n_struct] = A
    T[:m, -1] = b
    for a, i in enumerate(need_art):
        T[i, n_struct + a] = 1.0
        basis[i] = n_struct + a
    it = 0
    rule = pivot_rule
    if n_art:
        T[-1, n_struct:n_struct + n_art] = 1.0
        for i in need_art:
            T[-1] -= T[i]
        status, it, rule = _run_simplex(T, basis, n_struct + n_art, rule, max_iter, tol, it)
        if status == ITERATION_LIMIT:
            return LPResult(ITERATION_LIMIT, None, None, it, rule)
        if -T[-1, -1] > 1e-7 * max(1.0, float(np.abs(b).max())):
            return LPResult(INFEASIBLE, None, None, it, rule)
        # drive artificial variables out of the basis; drop redundant rows
        keep = np.ones(m + 1, bool)
        for i in range(m):
            if basis[i] >= n_struct:
                nz = np.flatnonzero(np.abs(T[i, :n_struct]) > 1e-9)
                if nz.size:
                    _pivot(T, i, int(nz[0]))
                    basis[i] = int(nz[0])
                else:
                    keep[i] = False
        T = T[keep]
        basis = [bv for bv, k in zip(basis, keep[:-1], strict=True) if k]
        T = np.hstack([T[:, :n_struct], T[:, -1:]])
    # phase 2
    cfull = np.concatenate([cy, np.zeros(m_ub)])
    T[-1, :] = 0.0
    T[-1, :n_struct] = cfull
    for i, bv in enumerate(basis):
        if cfull[bv] != 0.0:
            T[-1] -= cfull[bv] * T[i]
    status, it, rule = _run_simplex(T, basis, n_struct, rule, max_iter, tol, it)
    if status != OPTIMAL:
        return LPResult(status, None, None, it, rule)
    y = np.zeros(n_struct)
    for i, bv in enumerate(basis):
        y[bv] = T[i, -1]
    x = offset + M @ y[:ny]
    return LPResult(OPTIMAL, x, float(c @ x), it, rule)
