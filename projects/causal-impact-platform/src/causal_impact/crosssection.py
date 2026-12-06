"""Cross-sectional (selection-on-observables) estimators, implemented in numpy.

The panel is collapsed to one row per station:

* ``y_pre``  mean outcome over weeks before the first adoption in the panel (a covariate)
* ``y_post`` mean outcome over the common post window (weeks >= ``post_start``; by default the last
  adoption week, so every adopter is treated in every post-window week and no control is)
* covariates are pre-period means only (``contracts.pre_period_baseline``) -> nothing post-treatment

Estimand: ATT over the post window, i.e. the mean of (Y(1) - Y(0)) for adopting stations.

Estimators
* naive difference in means of ``y_post`` (Welch interval)
* regression adjustment: OLS of weekly outcome on D, centred covariates, D x centred covariates and
  week dummies over post-window station-weeks, standard errors clustered by station (CR1). With
  covariates centred at the treated mean the coefficient on D is the ATT under a linear outcome model.
* propensity score: logistic regression fitted by Newton-Raphson / IRLS (small ridge for stability)
* IPW (Hajek, ATT weights e/(1-e) on controls, normalised) and doubly robust AIPW for the ATT
  (outcome model fitted on controls), both after trimming e to ``trim`` and with a station bootstrap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config, CrossSectionConfig, DataConfig
from .contracts import DataContractError, pre_period_baseline


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    z = np.asarray(z, float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def logistic_irls(X: np.ndarray, d: np.ndarray, ridge: float = 1e-6, max_iter: int = 100,
                  tol: float = 1e-10) -> dict:
    """Logistic regression by Newton-Raphson (IRLS). ``X`` must contain an intercept column first.

    The ridge penalty (not applied to the intercept) keeps the Hessian invertible under separation.
    Returns ``{"beta", "converged", "n_iter"}``.
    """
    X = np.asarray(X, float)
    d = np.asarray(d, float)
    k = X.shape[1]
    beta = np.zeros(k)
    pen = np.full(k, ridge)
    pen[0] = 0.0
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        p = sigmoid(X @ beta)
        w = p * (1 - p)
        grad = X.T @ (d - p) - pen * beta
        hess = (X * w[:, None]).T @ X + np.diag(pen)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    return {"beta": beta, "converged": converged, "n_iter": it}


def ols_cluster(X: np.ndarray, y: np.ndarray, clusters: np.ndarray) -> dict:
    """OLS with cluster-robust CR1 covariance (the Stata/statsmodels small-sample correction).

    V = c * (X'X)^-1 [sum_g X_g' u_g u_g' X_g] (X'X)^-1,  c = G/(G-1) * (N-1)/(N-K).
    With one observation per cluster this is HC1.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    u = y - X @ beta
    codes = pd.factorize(pd.Series(clusters))[0]
    n_groups = int(codes.max()) + 1
    scores = np.zeros((n_groups, k))
    np.add.at(scores, codes, X * u[:, None])
    meat = scores.T @ scores
    c = n_groups / (n_groups - 1) * (n - 1) / (n - k)
    cov = c * xtx_inv @ meat @ xtx_inv
    return {"beta": beta, "cov": cov, "se": np.sqrt(np.clip(np.diag(cov), 0, None)),
            "n_clusters": n_groups, "resid": u}


def _design_att(X: np.ndarray, d: np.ndarray, centre: np.ndarray) -> np.ndarray:
    xc = X - centre
    return np.column_stack([np.ones(len(d)), d, xc, d[:, None] * xc])


def att_core(X: np.ndarray, y: np.ndarray, d: np.ndarray, trim: tuple[float, float] = (0.0, 1.0),
             ridge: float = 1e-6) -> dict:
    """Naive, regression, IPW and AIPW ATT estimates for one sample.

    ``X`` (n, k) standardised covariates without intercept, ``y`` (n,) or (n, m) outcomes, ``d`` 0/1.
    Propensity is shared across outcome columns. IPW/AIPW use rows with e inside ``trim``.
    """
    d = np.asarray(d, float)
    y2 = np.asarray(y, float)
    one_d = y2.ndim == 1
    if one_d:
        y2 = y2[:, None]
    t, c = d == 1, d == 0
    naive = y2[t].mean(0) - y2[c].mean(0)

    centre = X[t].mean(0)
    beta = np.linalg.lstsq(_design_att(X, d, centre), y2, rcond=None)[0]
    reg = beta[1]

    xi = np.column_stack([np.ones(len(d)), X])
    fit = logistic_irls(xi, d, ridge=ridge)
    e = sigmoid(xi @ fit["beta"])
    lo, hi = trim
    keep = (e >= lo) & (e <= hi)
    tk, ck = t & keep, c & keep
    w = e / (1 - e)
    wc = w[ck]
    ipw = y2[tk].mean(0) - (wc[:, None] * y2[ck]).sum(0) / wc.sum()

    b0 = np.linalg.lstsq(xi[c], y2[c], rcond=None)[0]
    resid = y2 - xi @ b0
    aipw = resid[tk].mean(0) - (wc[:, None] * resid[ck]).sum(0) / wc.sum()
    out = {"naive": naive, "regression": reg, "ipw": ipw, "aipw": aipw}
    if one_d:
        out = {k: float(v[0]) for k, v in out.items()}
    out.update(e=e, keep=keep, converged=fit["converged"])
    return out


def effective_sample_size(w: np.ndarray) -> float:
    """Kish effective sample size (sum w)^2 / sum w^2."""
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / (w ** 2).sum()) if w.size and (w ** 2).sum() > 0 else 0.0


def balance_table(X: np.ndarray, names: list[str], d: np.ndarray, e: np.ndarray,
                  keep: np.ndarray) -> list[dict]:
    """Standardised mean differences before weighting (all rows) and after ATT weighting (trimmed).

    The denominator is the unweighted pooled SD in both columns so the two are comparable.
    """
    t, c = d == 1, d == 0
    w = e / (1 - e)
    tk, ck = t & keep, c & keep
    rows = []
    for j, name in enumerate(names):
        x = X[:, j]
        sd = np.sqrt((x[t].var(ddof=1) + x[c].var(ddof=1)) / 2)
        before = (x[t].mean() - x[c].mean()) / sd if sd > 0 else 0.0
        wmean = np.average(x[ck], weights=w[ck])
        after = (x[tk].mean() - wmean) / sd if sd > 0 else 0.0
        rows.append({"covariate": name, "mean_treated": float(x[t].mean()),
                     "mean_control": float(x[c].mean()), "mean_control_weighted": float(wmean),
                     "smd_before": float(before), "smd_after": float(after)})
    return rows


def overlap_summary(e: np.ndarray, d: np.ndarray, keep: np.ndarray, trim: tuple[float, float],
                    bins: int = 20) -> dict:
    """Propensity histograms by arm, trimming counts and effective sample sizes."""
    t, c = d == 1, d == 0
    edges = np.linspace(0, 1, bins + 1)
    w = e / (1 - e)
    return {
        "bin_edges": edges.tolist(),
        "hist_treated": np.histogram(e[t], edges)[0].tolist(),
        "hist_control": np.histogram(e[c], edges)[0].tolist(),
        "trim": list(trim),
        "n_treated": int(t.sum()), "n_control": int(c.sum()),
        "n_trimmed_treated": int((t & ~keep).sum()), "n_trimmed_control": int((c & ~keep).sum()),
        "ess_control_weighted": effective_sample_size(w[c & keep]),
        "e_min_treated": float(e[t].min()), "e_max_control": float(e[c].max()),
        "e_min": float(e.min()), "e_max": float(e.max()),
    }


def standardise(X: np.ndarray) -> np.ndarray:
    """Column z-scores; constant columns become zero."""
    mu = X.mean(0)
    sd = X.std(0)
    return (X - mu) / np.where(sd > 0, sd, 1.0)


def station_dataset(df: pd.DataFrame, data: DataConfig, cs: CrossSectionConfig) -> dict:
    """Collapse the panel to one row per station with pre-period features and a post-window outcome."""
    u, t, g, y = data.unit, data.time, data.treatment, data.outcome
    first = df[g].min()
    post_start = int(cs.post_start if cs.post_start is not None else df[g].max())
    if post_start > int(df[t].max()):
        raise DataContractError(f"post_start {post_start} is after the last week in the panel")
    if post_start < int(df[g].max()):
        raise DataContractError("post_start must be >= the last adoption week so no adopter is "
                                "untreated inside the post window")
    pre = df[df[t] < first]
    post = df[df[t] >= post_start]
    sd = pd.DataFrame({
        "d": df.groupby(u)[g].first().notna().astype(int),
        "y_pre": pre.groupby(u)[y].mean(),
        "y_post": post.groupby(u)[y].mean(),
    })
    feats: list[str] = []
    if data.covariates:
        base = pre_period_baseline(df, data)
        for cov in data.covariates:
            col = f"pre_{cov}"
            vals = base[cov]
            if cs.log_covariates and (vals.dropna() >= 0).all():
                col = f"log1p_pre_{cov}"
                vals = np.log1p(vals)
            sd[col] = vals
            feats.append(col)
    if cs.include_pre_outcome:
        feats.append("y_pre")
    if data.segment and data.segment in df.columns:
        sd["segment"] = df.groupby(u)[data.segment].first()
    if "true_effect" in df.columns:
        sd["true_post"] = post.groupby(u)["true_effect"].mean()
    forbidden = {"y_post", "d", "true_post", y, g, *data.forbidden_columns}
    leaky = sorted(set(feats) & forbidden)
    if leaky:
        raise DataContractError(f"leaky features in station dataset: {leaky}")
    n0 = len(sd)
    sd = sd.dropna(subset=["y_post", *feats])
    if sd["d"].nunique() < 2:
        raise DataContractError("station dataset needs both adopters and non-adopters")
    return {"frame": sd, "features": feats, "post_start": post_start, "pre_end": int(first) - 1,
            "n_dropped_incomplete": int(n0 - len(sd))}


def station_week_regression(df: pd.DataFrame, data: DataConfig, sdata: dict) -> dict:
    """Regression adjustment on post-window station-weeks, clustered by station (CR1)."""
    u, t, y = data.unit, data.time, data.outcome
    frame, feats = sdata["frame"], sdata["features"]
    post = df[(df[t] >= sdata["post_start"]) & df[u].isin(frame.index)].dropna(subset=[y])
    X_st = standardise(frame[feats].to_numpy(float))
    d_st = frame["d"].to_numpy(float)
    centre = X_st[d_st == 1].mean(0)
    pos = pd.Series(np.arange(len(frame)), index=frame.index)
    rows = pos.loc[post[u]].to_numpy()
    X = X_st[rows]
    dd = d_st[rows]
    weeks = post[t].to_numpy()
    wk = pd.get_dummies(pd.Series(weeks), drop_first=True).to_numpy(float)
    Z = np.column_stack([_design_att(X, dd, centre), wk])
    fit = ols_cluster(Z, post[y].to_numpy(float), post[u].to_numpy())
    est, se = float(fit["beta"][1]), float(fit["se"][1])
    return {"estimate": est, "se": se, "ci_low": est - 1.96 * se, "ci_high": est + 1.96 * se,
            "n_rows": int(len(post)), "n_clusters": fit["n_clusters"], "se_type": "CR1 by station"}


def _welch(y: np.ndarray, d: np.ndarray) -> dict:
    a, b = y[d == 1], y[d == 0]
    est = float(a.mean() - b.mean())
    se = float(np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size))
    return {"estimate": est, "se": se, "ci_low": est - 1.96 * se, "ci_high": est + 1.96 * se}


def stratified_bootstrap_indices(d: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n) row indices resampled with replacement within treatment arms."""
    rng = np.random.default_rng(seed)
    idx_t, idx_c = np.flatnonzero(d == 1), np.flatnonzero(d == 0)
    bt = rng.choice(idx_t, size=(n_boot, idx_t.size), replace=True)
    bc = rng.choice(idx_c, size=(n_boot, idx_c.size), replace=True)
    return np.concatenate([bt, bc], axis=1)


def _summ(point: float, draws: np.ndarray, alpha: float) -> dict:
    draws = draws[np.isfinite(draws)]
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {"estimate": float(point), "se": float(draws.std(ddof=1)), "ci_low": float(lo),
            "ci_high": float(hi)}


def cross_sectional_estimates(df: pd.DataFrame, cfg: Config, n_boot: int | None = None,
                              bootstrap: bool = True) -> dict:
    """All station-level estimators with overlap, balance and truth (when simulated)."""
    cs, est_cfg = cfg.cross_section, cfg.estimation
    sdata = station_dataset(df, cfg.data, cs)
    frame, feats = sdata["frame"], sdata["features"]
    X = standardise(frame[feats].to_numpy(float))
    y = frame["y_post"].to_numpy(float)
    d = frame["d"].to_numpy(float)
    core = att_core(X, y, d, cs.trim, cs.ridge)
    e, keep = core["e"], core["keep"]

    out = {"estimand": f"ATT, post window weeks >= {sdata['post_start']}",
           "post_start": sdata["post_start"], "pre_end": sdata["pre_end"],
           "n_stations": int(len(frame)), "n_dropped_incomplete": sdata["n_dropped_incomplete"],
           "features": feats, "propensity_converged": bool(core["converged"])}
    out["naive_difference"] = _welch(y, d)
    out["regression"] = station_week_regression(df, cfg.data, sdata)
    out["regression"]["station_level_estimate"] = core["regression"]

    B = n_boot or est_cfg.n_boot
    if bootstrap:
        idx = stratified_bootstrap_indices(d, B, est_cfg.seed + 7)
        draws = {"ipw": [], "aipw": []}
        for b in range(B):
            ii = idx[b]
            r = att_core(X[ii], y[ii], d[ii], cs.trim, cs.ridge)
            draws["ipw"].append(r["ipw"])
            draws["aipw"].append(r["aipw"])
        out["ipw"] = _summ(core["ipw"], np.array(draws["ipw"]), est_cfg.alpha)
        out["aipw"] = _summ(core["aipw"], np.array(draws["aipw"]), est_cfg.alpha)
    else:
        out["ipw"] = {"estimate": core["ipw"]}
        out["aipw"] = {"estimate": core["aipw"]}
    for k in ("ipw", "aipw"):
        out[k]["n_boot"] = B if bootstrap else 0
    untrim = att_core(X, y, d, (0.0, 1.0), cs.ridge)
    out["ipw_untrimmed"] = float(untrim["ipw"])
    out["aipw_untrimmed"] = float(untrim["aipw"])

    out["overlap"] = overlap_summary(e, d, keep, cs.trim)
    out["balance"] = balance_table(X, feats, d, e, keep)
    out["sd_y_post_control"] = float(y[d == 0].std(ddof=1))
    if "true_post" in frame.columns:
        tp = frame["true_post"].to_numpy(float)
        out["true_value"] = float(tp[d == 1].mean())
        out["true_value_trimmed"] = float(tp[(d == 1) & keep].mean())
    return out
