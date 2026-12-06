"""Scenario builder: demand from P50/P90 quantiles, vehicle breakdowns and charger downtime."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from .data import FleetInstance

Z90 = 1.2815515655446004  # standard normal 0.90 quantile


def lognormal_from_quantiles(p50: np.ndarray, p90: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lognormal (mu, sigma) matching the given median and 90th percentile (zero median -> zero demand)."""
    p50 = np.asarray(p50, float)
    p90 = np.asarray(p90, float)
    safe50 = np.where(p50 > 0, p50, 1.0)
    mu = np.log(safe50)
    sigma = np.where((p50 > 0) & (p90 > p50), (np.log(np.maximum(p90, safe50)) - mu) / Z90, 0.0)
    return mu, sigma


@dataclass
class ScenarioSet:
    scenario_id: str
    demand: np.ndarray        # (S, Z)
    prob: np.ndarray          # (S,)
    seed: int
    multiplier: float
    correlation: float


def scenario_id_for(**params) -> str:
    """Deterministic id of a scenario set (inputs + seed)."""
    blob = json.dumps(params, sort_keys=True, default=lambda o: np.asarray(o).tolist())
    return "scn-" + hashlib.sha256(blob.encode()).hexdigest()[:10]


_A = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
      -3.066479806614716e+01, 2.506628277459239e+00]
_B = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
      -1.328068155288572e+01]
_C = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
      4.374664141464968e+00, 2.938163982698783e+00]
_D = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]


def norm_ppf(p: np.ndarray) -> np.ndarray:
    """Inverse standard normal CDF (Acklam's rational approximation, |rel err| < 1.2e-9)."""
    p = np.asarray(p, float)
    out = np.empty_like(p)
    lo, hi = p < 0.02425, p > 1 - 0.02425
    mid = ~(lo | hi)
    q = np.sqrt(-2 * np.log(p[lo]))
    out[lo] = ((((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5])
               / ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1))
    q = p[mid] - 0.5
    r = q * q
    out[mid] = ((((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r + _A[5]) * q
                / (((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r + _B[4]) * r + 1))
    q = np.sqrt(-2 * np.log(1 - p[hi]))
    out[hi] = -((((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5])
                / ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1))
    return out


def demand_scenarios(p50: np.ndarray, p90: np.ndarray, n: int, correlation: float, seed: int,
                     multiplier: float = 1.0, sampling: str = "mc") -> ScenarioSet:
    """Correlated lognormal demand: one network factor (weight sqrt(rho)) plus zone noise; integer units.

    sampling="mc" is plain Monte Carlo (use for evaluation: standard errors are valid);
    sampling="lhs" is Latin hypercube in the normal scores (use for in-sample optimisation: lower variance).
    """
    rng = np.random.default_rng(seed)
    mu, sigma = lognormal_from_quantiles(p50, p90)
    Z = len(mu)
    if sampling == "lhs":
        strata = np.argsort(rng.random((Z + 1, n)), axis=1).T
        zs = norm_ppf((strata + rng.random((n, Z + 1))) / n)
        g, e = zs[:, :1], zs[:, 1:]
    else:
        g = rng.standard_normal((n, 1))
        e = rng.standard_normal((n, Z))
    zscore = np.sqrt(correlation) * g + np.sqrt(1 - correlation) * e
    d = np.exp(mu[None, :] + sigma[None, :] * zscore) * multiplier
    d = np.where(np.asarray(p50)[None, :] > 0, np.round(d), 0.0)
    sid = scenario_id_for(p50=p50, p90=p90, n=n, rho=correlation, seed=seed, mult=multiplier,
                          sampling=sampling)
    return ScenarioSet(sid, d, np.full(n, 1.0 / n), seed, multiplier, correlation)


def quantile_scenario(inst: FleetInstance, q: str, multiplier: float = 1.0) -> ScenarioSet:
    """Single deterministic scenario at P50 or P90."""
    d = (inst.p50 if q == "p50" else inst.p90)[None, :] * multiplier
    sid = scenario_id_for(q=q, p50=inst.p50, p90=inst.p90, mult=multiplier)
    return ScenarioSet(sid, d.astype(float), np.ones(1), -1, multiplier, 0.0)


def sample_disruptions(inst: FleetInstance, X: np.ndarray, n: int, breakdown_p: float,
                       charger_down_p: float, seed: int) -> np.ndarray:
    """Vehicles actually usable per scenario, shape (n, K, Z).

    Each planned vehicle breaks down independently with probability `breakdown_p`. Each charger is down
    with probability `charger_down_p`; EVs that cannot be recharged overnight are idle (the EV type with the
    longest charge time is idled first).
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, int)
    avail = rng.binomial(np.broadcast_to(X, (n, *X.shape)), 1.0 - breakdown_p)
    if charger_down_p > 0 and inst.is_ev.any():
        up = rng.binomial(np.broadcast_to(inst.chargers, (n, inst.Z)), 1.0 - charger_down_p)
        order = np.argsort(-inst.charge_hours)
        hours = up * inst.charger_window_hours
        for k in order:
            if not inst.is_ev[k]:
                continue
            fits = np.floor(hours / inst.charge_hours[k] + 1e-9).astype(int)
            use = np.minimum(avail[:, k, :], fits)
            avail[:, k, :] = use
            hours = hours - use * inst.charge_hours[k]
    return avail
