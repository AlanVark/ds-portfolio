"""Synthetic experiment generators with known truth (IID, clustered, paired, counts, missingness, SRM).

All generators take a ``numpy.random.Generator`` so every validation result is reproducible from its
seed. ``simulate_hillstrom_like`` produces a frame in the exact schema of the public Hillstrom e-mail
experiment so the full pipeline can be demonstrated and tested without the raw file.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .distributions import norm_ppf


def sim_continuous(rng: np.random.Generator, n_treatment: int, n_control: int, effect: float = 0.0,
                   sd: float = 1.0, dist: str = "normal", sd_ratio: float = 1.0):
    """Two independent samples; ``dist`` normal or lognormal (heavy right tail, same mean shift)."""
    if dist == "normal":
        t = rng.normal(effect, sd * sd_ratio, n_treatment)
        c = rng.normal(0.0, sd, n_control)
    elif dist == "lognormal":
        t = rng.lognormal(0.0, 1.0, n_treatment) * sd + effect
        c = rng.lognormal(0.0, 1.0, n_control) * sd
    else:
        raise ValueError("dist must be 'normal' or 'lognormal'")
    return t, c


def sim_binary(rng: np.random.Generator, n_treatment: int, n_control: int, p_control: float,
               lift: float = 0.0):
    """Bernoulli outcomes with an absolute lift on the treatment arm."""
    return (rng.random(n_treatment) < p_control + lift).astype(float), \
        (rng.random(n_control) < p_control).astype(float)


def sim_counts(rng: np.random.Generator, n_treatment: int, n_control: int, rate: float,
               rate_ratio: float = 1.0, exposure_range=(0.5, 1.5), dispersion: float | None = None):
    """Event counts with per-unit exposure. ``dispersion`` k gives negative-binomial (gamma-Poisson)."""
    et = rng.uniform(*exposure_range, n_treatment)
    ec = rng.uniform(*exposure_range, n_control)
    mt, mc = rate * rate_ratio * et, rate * ec
    if dispersion is not None:
        mt = mt * rng.gamma(dispersion, 1 / dispersion, n_treatment)
        mc = mc * rng.gamma(dispersion, 1 / dispersion, n_control)
    return rng.poisson(mt).astype(float), rng.poisson(mc).astype(float), et, ec


def sim_clustered(rng: np.random.Generator, n_clusters: int, cluster_size: int, icc: float,
                  effect: float = 0.0, assignment: str = "cluster") -> pd.DataFrame:
    """Random-intercept outcomes y = u_g + e with Var(u)/(Var(u)+Var(e)) = icc (total variance 1).

    ``assignment="cluster"`` randomizes whole clusters (half treated); ``"individual"`` randomizes units.
    """
    g = np.repeat(np.arange(n_clusters), cluster_size)
    u = rng.normal(0, np.sqrt(icc), n_clusters)[g]
    e = rng.normal(0, np.sqrt(1 - icc), g.size)
    if assignment == "cluster":
        treated = rng.permutation(np.r_[np.ones(n_clusters // 2), np.zeros(n_clusters - n_clusters // 2)])
        d = treated[g]
    elif assignment == "individual":
        d = (rng.random(g.size) < 0.5).astype(float)
    else:
        raise ValueError("assignment must be 'cluster' or 'individual'")
    return pd.DataFrame({"cluster": g, "treatment": d, "y": u + e + effect * d})


def sim_paired(rng: np.random.Generator, n: int, effect: float = 0.0, rho: float = 0.6, sd: float = 1.0):
    """Pre/post (or matched-pair) outcomes with within-pair correlation rho."""
    z1 = rng.normal(0, 1, n)
    z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.normal(0, 1, n)
    return sd * z2 + effect, sd * z1


def sim_paired_binary(rng: np.random.Generator, n: int, p_control: float, lift: float = 0.0,
                      rho: float = 0.5):
    """Correlated binary pairs via a thresholded bivariate normal; returns the McNemar 2x2 table."""
    za = rng.normal(0, 1, n)
    zb = rho * za + np.sqrt(1 - rho ** 2) * rng.normal(0, 1, n)
    a = za < norm_ppf(p_control + lift)
    b = zb < norm_ppf(p_control)
    return np.array([[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]])


def sim_with_covariate(rng: np.random.Generator, n_treatment: int, n_control: int, rho: float,
                       effect: float = 0.0):
    """Outcome Y and pre-period covariate X with corr(Y, X) = rho (for CUPED)."""
    out = []
    for n, eff in ((n_treatment, effect), (n_control, 0.0)):
        x = rng.normal(0, 1, n)
        y = rho * x + np.sqrt(1 - rho ** 2) * rng.normal(0, 1, n) + eff
        out += [y, x]
    return tuple(out)  # y_t, x_t, y_c, x_c


def sim_ratio(rng: np.random.Generator, n_treatment: int, n_control: int, p_click: float = 0.1,
              lift: float = 0.0, mean_views: float = 5.0, user_sd: float = 0.6):
    """Per-user clicks / page views with user-level heterogeneity (views are not independent)."""
    out = []
    for n, eff in ((n_treatment, lift), (n_control, 0.0)):
        views = 1 + rng.poisson(mean_views - 1, n)
        logit = np.log(p_click / (1 - p_click)) + rng.normal(0, user_sd, n)
        p = 1 / (1 + np.exp(-logit)) + eff
        clicks = rng.binomial(views, np.clip(p, 0, 1))
        out += [clicks.astype(float), views.astype(float)]
    return tuple(out)  # clicks_t, views_t, clicks_c, views_c


def sim_multiple_endpoints(rng: np.random.Generator, n_per_arm: int, k: int, rho: float = 0.3,
                           effects=None):
    """k correlated continuous endpoints (equicorrelation rho); returns (treatment, control) n x k."""
    eff = np.zeros(k) if effects is None else np.asarray(effects, float)
    cov = np.full((k, k), rho) + np.eye(k) * (1 - rho)
    chol = np.linalg.cholesky(cov)
    t = rng.normal(0, 1, (n_per_arm, k)) @ chol.T + eff
    c = rng.normal(0, 1, (n_per_arm, k)) @ chol.T
    return t, c


def apply_missingness(rng: np.random.Generator, y, rate: float, mechanism: str = "mcar") -> np.ndarray:
    """Set outcomes to NaN: MCAR (uniform) or MNAR (higher values more likely missing)."""
    yv = np.asarray(y, float).copy()
    if mechanism == "mcar":
        miss = rng.random(yv.size) < rate
    elif mechanism == "mnar":
        z = (yv - yv.mean()) / (yv.std() or 1.0)
        p = 1 / (1 + np.exp(-(np.log(rate / (1 - rate)) + 1.5 * z)))
        miss = rng.random(yv.size) < p
    else:
        raise ValueError("mechanism must be 'mcar' or 'mnar'")
    yv[miss] = np.nan
    return yv


def sim_assignment_counts(rng: np.random.Generator, n_total: int, shares, logging_loss=None) -> np.ndarray:
    """Arm counts from a multinomial assignment; ``logging_loss`` drops a share of one arm (SRM)."""
    counts = rng.multinomial(n_total, np.asarray(shares, float)).astype(float)
    if logging_loss:
        arm, share = logging_loss
        counts[arm] = rng.binomial(int(counts[arm]), 1 - share)
    return counts


_HIST_EDGES = [0, 100, 200, 350, 500, 750, 1000, np.inf]
_HIST_LABELS = ["1) $0 - $100", "2) $100 - $200", "3) $200 - $350", "4) $350 - $500", "5) $500 - $750",
                "6) $750 - $1,000", "7) $1,000 +"]


def simulate_hillstrom_like(n: int = 6000, seed: int = 0, visit_lift=(0.07, 0.045),
                            conversion_lift=(0.006, 0.003), spend_per_conversion: float = 110.0,
                            shares=(1 / 3, 1 / 3, 1 / 3)) -> pd.DataFrame:
    """Synthetic customers in the Hillstrom schema with known per-arm effects.

    Arms (control first): No E-Mail, Mens E-Mail, Womens E-Mail. ``visit_lift`` and ``conversion_lift``
    are absolute lifts for (Mens, Womens). Spend is zero unless converted, then lognormal around
    ``spend_per_conversion`` (heavy tailed).
    """
    rng = np.random.default_rng(seed)
    arms = np.array(["No E-Mail", "Mens E-Mail", "Womens E-Mail"])
    arm_idx = rng.choice(3, n, p=list(shares))
    history = np.round(np.exp(rng.normal(5.2, 1.0, n)) + 29.99, 2)
    cats = pd.cut(history, _HIST_EDGES, labels=_HIST_LABELS, right=False)
    mens = (rng.random(n) < 0.55).astype(int)
    womens = np.where(mens == 0, 1, (rng.random(n) < 0.5).astype(int))
    zx = (np.log(history) - 5.2)
    base_visit = np.clip(0.10 + 0.02 * zx, 0.01, 0.9)
    base_conv = np.clip(0.006 + 0.002 * zx, 0.0005, 0.5)
    vl = np.r_[0.0, visit_lift][arm_idx]
    cl = np.r_[0.0, conversion_lift][arm_idx]
    visit = (rng.random(n) < base_visit + vl).astype(int)
    p_conv_given_visit = np.clip((base_conv + cl) / (base_visit + vl), 0, 1)
    conversion = (visit == 1) & (rng.random(n) < p_conv_given_visit)
    spend = np.where(conversion, np.round(rng.lognormal(np.log(spend_per_conversion) - 0.5, 1.0, n), 2), 0.0)
    return pd.DataFrame({
        "recency": rng.integers(1, 13, n),
        "history_segment": np.asarray(cats.astype(str)),
        "history": history,
        "mens": mens,
        "womens": womens,
        "zip_code": rng.choice(["Surburban", "Urban", "Rural"], n, p=[0.45, 0.4, 0.15]),
        "newbie": (rng.random(n) < 0.5).astype(int),
        "channel": rng.choice(["Web", "Phone", "Multichannel"], n, p=[0.44, 0.44, 0.12]),
        "segment": arms[arm_idx],
        "visit": visit,
        "conversion": conversion.astype(int),
        "spend": spend,
    })
