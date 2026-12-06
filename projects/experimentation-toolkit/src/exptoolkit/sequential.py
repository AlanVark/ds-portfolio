"""Sequential monitoring: why peeking inflates Type I error, and the alpha-spending fix.

Boundaries are computed exactly (up to quadrature error) by the Armitage-McPherson-Rowe recursion on
the Brownian-motion score process S(t) ~ N(0, t): the density of S on the continuation region is
propagated look by look and each boundary is solved by bisection so that the probability of first
crossing at look k equals the alpha spent between looks k-1 and k (Lan & DeMets 1983).
"""
from __future__ import annotations

import math

import numpy as np

from .distributions import norm_cdf, norm_ppf, norm_sf


def obf_spending(t, alpha: float = 0.05):
    """Two-sided Lan-DeMets O'Brien-Fleming-type spending: alpha(t) = 4 - 4 Phi(z_{1-alpha/4} / sqrt(t)).

    This is the one-sided OBF function 2 - 2 Phi(z_{1-a/2} / sqrt(t)) applied to a = alpha / 2 per side
    and doubled, the convention of gsDesign / ldbounds / East (5 equal looks, alpha 0.05 ->
    4.877, 3.357, 2.680, 2.290, 2.031).
    """
    tt = np.asarray(t, float)
    return 4 * norm_sf(norm_ppf(1 - alpha / 4) / np.sqrt(tt))  # upper-tail form: no cancellation at small t


def pocock_spending(t, alpha: float = 0.05):
    """Lan-DeMets Pocock-type spending: alpha(t) = alpha log(1 + (e - 1) t)."""
    return alpha * np.log1p((math.e - 1) * np.asarray(t, float))


def _sq_simpson_weights(m: int, width: float) -> np.ndarray:
    w = np.ones(m)
    w[1:-1:2], w[2:-1:2] = 4.0, 2.0
    return w * width / (3 * (m - 1))


def group_sequential_bounds(looks: int = 5, alpha: float = 0.05, spending: str = "obf",
                            info_times=None, grid: int = 801) -> dict:
    """Two-sided symmetric z-boundaries for a group-sequential design with alpha spending.

    Returns z boundaries per look, nominal two-sided p thresholds and cumulative alpha spent.
    """
    t = np.arange(1, looks + 1) / looks if info_times is None else np.asarray(info_times, float)
    if t.size < 1 or (np.diff(t) <= 0).any() or t[-1] > 1 + 1e-12 or t[0] <= 0:
        raise ValueError("info_times must be increasing in (0, 1]")
    spend_fn = {"obf": obf_spending, "pocock": pocock_spending}.get(spending)
    if spend_fn is None:
        raise ValueError("spending must be 'obf' or 'pocock'")
    cum = np.asarray(spend_fn(t, alpha), float)
    inc = np.diff(np.r_[0.0, cum])
    m = grid if grid % 2 else grid + 1
    bounds = []
    # -ppf(p/2) instead of ppf(1 - p/2): with many looks the first increment is ~1e-23 and 1 - p/2 == 1.0
    b1 = -norm_ppf(inc[0] / 2) if inc[0] > 0 else math.inf
    bounds.append(float(b1))
    c = min(b1, 12.0) * math.sqrt(t[0])  # beyond 12 SD the continuation density is numerically zero
    u = np.linspace(-c, c, m)
    f = np.exp(-0.5 * u ** 2 / t[0]) / math.sqrt(2 * math.pi * t[0])
    w = _sq_simpson_weights(m, 2 * c)
    for k in range(1, t.size):
        dt = t[k] - t[k - 1]
        sd = math.sqrt(dt)
        mass = w * f

        def cross(bk, mass=mass, u=u, sd=sd, tk=t[k]):
            ck = bk * math.sqrt(tk)
            return float((mass * (norm_sf((ck - u) / sd) + norm_cdf((-ck - u) / sd))).sum())

        if inc[k] <= 0:
            bk = math.inf
        else:
            lo, hi = 0.0, 40.0
            for _ in range(80):
                mid = (lo + hi) / 2
                if cross(mid) > inc[k]:
                    lo = mid
                else:
                    hi = mid
            bk = (lo + hi) / 2
        bounds.append(float(bk))
        ck = min(bk, 12.0) * math.sqrt(t[k])
        s = np.linspace(-ck, ck, m)
        kern = np.exp(-0.5 * ((s[:, None] - u[None, :]) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
        f = kern @ mass
        u, w = s, _sq_simpson_weights(m, 2 * ck)
    z = np.array(bounds)
    return {"looks": int(t.size), "info_times": t.tolist(), "spending": spending, "alpha": alpha,
            "z_bounds": z.tolist(), "nominal_p": (2 * norm_sf(z)).tolist(), "cumulative_alpha": cum.tolist()}


def peeking_simulation(looks: int = 5, n_per_look: int = 50, reps: int = 10000, alpha: float = 0.05,
                       seed: int = 0, effect: float = 0.0, sd: float = 1.0, bounds=None) -> dict:
    """Simulate an A/B test analysed after every batch of ``n_per_look`` units per arm.

    Compares three stopping rules on the same simulated data: stop at the first look with |z| > 1.96
    (naive peeking), analyse once at the end (fixed horizon) and stop at the first crossing of the
    alpha-spending boundary. Returns rejection rates with Monte Carlo SEs.
    """
    rng = np.random.default_rng(seed)
    n_tot = looks * n_per_look
    chunk = max(1, min(reps, 4_000_000 // (2 * n_tot)))
    z_crit = norm_ppf(1 - alpha / 2)
    if bounds is None:
        bounds = group_sequential_bounds(looks, alpha, "obf")["z_bounds"] if looks > 1 else [z_crit]
    bz = np.asarray(bounds, float)
    naive = fixed = seq = 0
    stop_look_sum = 0.0
    ns = np.arange(1, looks + 1) * n_per_look
    done = 0
    while done < reps:
        k = min(chunk, reps - done)
        a = rng.normal(effect, sd, (k, n_tot))
        b = rng.normal(0.0, sd, (k, n_tot))
        idx = ns - 1
        sa, sb = np.cumsum(a, 1)[:, idx], np.cumsum(b, 1)[:, idx]
        qa, qb = np.cumsum(a * a, 1)[:, idx], np.cumsum(b * b, 1)[:, idx]
        ma, mb = sa / ns, sb / ns
        va = (qa - ns * ma ** 2) / (ns - 1)
        vb = (qb - ns * mb ** 2) / (ns - 1)
        z = (ma - mb) / np.sqrt(va / ns + vb / ns)
        naive += int((np.abs(z) > z_crit).any(1).sum())
        fixed += int((np.abs(z[:, -1]) > z_crit).sum())
        crossed = np.abs(z) > bz[None, :]
        hit = crossed.any(1)
        seq += int(hit.sum())
        first = np.where(hit, crossed.argmax(1) + 1, looks)
        stop_look_sum += float(first.sum())
        done += k

    def _rate(x):
        p = x / reps
        return {"rate": p, "mc_se": math.sqrt(p * (1 - p) / reps)}

    return {"looks": looks, "n_per_look": n_per_look, "reps": reps, "seed": seed, "effect": effect,
            "naive_peeking": _rate(naive), "fixed_horizon": _rate(fixed), "alpha_spending": _rate(seq),
            "bounds": bz.tolist(), "mean_stop_look_alpha_spending": stop_look_sum / reps}
