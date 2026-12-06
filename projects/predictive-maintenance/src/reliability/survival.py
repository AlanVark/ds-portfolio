"""Survival analysis in numpy: Kaplan-Meier, Weibull MLE with censoring, Cox PH (Newton, Breslow ties)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def kaplan_meier(time, event, z: float = 1.96) -> pd.DataFrame:
    """Product-limit estimator with Greenwood variance and log(-log) pointwise CI.

    Censored subjects (event = 0) leave the risk set after their time without a death; at tied times
    deaths are processed before censorings (standard convention).
    """
    t = np.asarray(time, float)
    e = np.asarray(event, int)
    if len(t) == 0:
        raise ValueError("kaplan_meier needs at least one subject")
    uniq = np.unique(t)
    n_risk = np.array([(t >= u).sum() for u in uniq])
    d = np.array([((t == u) & (e == 1)).sum() for u in uniq])
    c = np.array([((t == u) & (e == 0)).sum() for u in uniq])
    frac = 1 - d / n_risk
    surv = np.cumprod(frac)
    with np.errstate(divide="ignore", invalid="ignore"):
        gw = np.cumsum(np.where(n_risk > d, d / (n_risk * (n_risk - d)), 0.0))
        loglog = np.log(-np.log(surv))
        se = np.sqrt(gw) / np.abs(np.log(surv))
        lo = np.exp(-np.exp(loglog + z * se))
        hi = np.exp(-np.exp(loglog - z * se))
    ok = (surv > 0) & (surv < 1)
    lo = np.where(ok, lo, surv)
    hi = np.where(ok, hi, surv)
    return pd.DataFrame({"time": uniq, "n_risk": n_risk, "n_event": d, "n_censor": c, "survival": surv,
                         "ci_low": lo, "ci_high": hi})


def km_median(km: pd.DataFrame) -> float | None:
    """First time the KM curve drops to <= 0.5 (None if it never does)."""
    hit = km[km["survival"] <= 0.5]
    return None if hit.empty else float(hit["time"].iloc[0])


def truncate_to_censor(lifetimes, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Right-censor by an independent administrative cut-off (simulated end of observation).

    A random `frac` of subjects gets a cut-off C ~ Uniform(min life, max life), drawn independently of
    its own lifetime (KM and the likelihoods assume non-informative censoring). The subject is censored
    at C when C < life; otherwise its failure is still observed. Returns (time, event).
    """
    life = np.asarray(lifetimes, float)
    rng = np.random.default_rng(seed)
    n_c = int(round(frac * len(life)))
    pick = rng.choice(len(life), size=n_c, replace=False)
    cut = np.full(len(life), np.inf)
    cut[pick] = np.floor(rng.uniform(life.min(), life.max(), n_c))
    e = (life <= cut).astype(int)
    t = np.where(e == 1, life, np.maximum(cut, 1.0))
    return t, e


def weibull_mle(time, event, max_iter: int = 100, tol: float = 1e-10) -> dict:
    """Weibull(shape k, scale lam) MLE with right censoring via Newton on the profile likelihood in k.

    For fixed k the scale has the closed form lam^k = sum(t^k) / d (d = number of events).
    """
    t = np.asarray(time, float)
    e = np.asarray(event, int)
    d = int(e.sum())
    if d == 0:
        raise ValueError("weibull_mle needs at least one observed event")
    s = t.max()
    lt = np.log(t / s)
    sum_le = float(lt[e == 1].sum())

    def derivs(k):
        w = np.exp(k * lt)
        s0, s1, s2 = w.sum(), (w * lt).sum(), (w * lt * lt).sum()
        g = d / k - d * s1 / s0 + sum_le
        h = -d / k ** 2 - d * (s2 * s0 - s1 ** 2) / s0 ** 2
        return g, h

    k = 1.0
    for _ in range(max_iter):
        g, h = derivs(k)
        step = -g / h
        k_new = k + step
        while k_new <= 0:
            step /= 2
            k_new = k + step
        if abs(k_new - k) < tol:
            k = k_new
            break
        k = k_new
    g, h = derivs(k)
    lam_scaled = (np.exp(k * lt).sum() / d) ** (1 / k)
    lam = lam_scaled * s
    ll = float(np.sum(e * (np.log(k) - k * np.log(lam) + (k - 1) * np.log(t))) - np.sum((t / lam) ** k))
    return {"shape": float(k), "scale": float(lam), "loglik": ll, "shape_se": float(np.sqrt(-1 / h)),
            "n": int(len(t)), "events": d}


def weibull_survival(t, shape: float, scale: float) -> np.ndarray:
    return np.exp(-(np.asarray(t, float) / scale) ** shape)


def cox_ph(time, event, X, l2: float = 0.0, max_iter: int = 50, tol: float = 1e-9) -> dict:
    """Cox proportional hazards by Newton-Raphson on the Breslow partial likelihood.

    Covariates are standardised internally for stability; coefficients and SEs are returned on the
    original scale. Returns beta, se, hazard ratios, z, log partial likelihood and Breslow baseline.
    """
    T = np.asarray(time, float)
    E = np.asarray(event, int)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    mu = X.mean(0)
    sd = X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - mu) / sd
    order = np.argsort(T, kind="stable")
    T, E, Z = T[order], E[order], Z[order]
    n, p = Z.shape
    ev_times = np.unique(T[E == 1])
    first = np.searchsorted(T, ev_times, side="left")
    d_t = np.array([int(((T == u) & (E == 1)).sum()) for u in ev_times])
    sum_x_events = Z[E == 1].sum(0)

    def pieces(beta):
        w = np.exp(Z @ beta)
        c0 = np.cumsum(w[::-1])[::-1]
        c1 = np.cumsum((w[:, None] * Z)[::-1], axis=0)[::-1]
        c2 = np.cumsum((w[:, None, None] * Z[:, :, None] * Z[:, None, :])[::-1], axis=0)[::-1]
        s0, s1, s2 = c0[first], c1[first], c2[first]
        ll = float((Z[E == 1] @ beta).sum() - (d_t * np.log(s0)).sum())
        m = s1 / s0[:, None]
        grad = sum_x_events - (d_t[:, None] * m).sum(0)
        hess = -(d_t[:, None, None] * (s2 / s0[:, None, None] - m[:, :, None] * m[:, None, :])).sum(0)
        return ll - 0.5 * l2 * beta @ beta, grad - l2 * beta, hess - l2 * np.eye(p), s0

    beta = np.zeros(p)
    ll0 = pieces(beta)[0]
    ll = ll0
    for _ in range(max_iter):
        ll, g, h, _ = pieces(beta)
        step = np.linalg.solve(h, -g)
        t_step = 1.0
        while pieces(beta + t_step * step)[0] < ll - 1e-12 and t_step > 1e-4:
            t_step /= 2
        beta = beta + t_step * step
        if np.max(np.abs(t_step * step)) < tol:
            break
    ll, g, h, s0 = pieces(beta)
    cov = np.linalg.inv(-h)
    beta_o = beta / sd
    se_o = np.sqrt(np.diag(cov)) / sd
    base_haz = np.cumsum(d_t / s0)
    return {"beta": beta_o.tolist(), "se": se_o.tolist(), "hazard_ratio": np.exp(beta_o).tolist(),
            "hazard_ratio_per_sd": np.exp(beta).tolist(),
            "z": (beta_o / se_o).tolist(), "loglik": ll, "loglik_null": ll0,
            "lr_stat": float(2 * (ll - ll0)), "baseline_times": ev_times.tolist(),
            "baseline_cumhaz": base_haz.tolist(), "x_mean": mu.tolist(), "n": int(n), "events": int(E.sum())}


def concordance_index(time, event, risk) -> float:
    """Harrell's C: among comparable pairs, share where the higher-risk subject fails first."""
    t = np.asarray(time, float)
    e = np.asarray(event, int)
    r = np.asarray(risk, float)
    num = den = 0.0
    for i in np.flatnonzero(e == 1):
        comp = t > t[i]
        den += comp.sum()
        num += (r[i] > r[comp]).sum() + 0.5 * (r[i] == r[comp]).sum()
    return float(num / den) if den else float("nan")
