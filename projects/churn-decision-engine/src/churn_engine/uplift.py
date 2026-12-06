"""Causal uplift on the randomized Hillstrom email experiment.

Separate from churn: Hillstrom outcomes are never used as churn labels.

T-learner and X-learner with numpy gradient boosting, Qini and uplift curves on a randomized holdout, and
policy value under a contact budget for targeting by uplift vs by "risk" (low predicted response without
the email) vs random. Randomization makes the difference in means within any targeted set an unbiased
estimate of its incremental response."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import GBMConfig, UpliftConfig
from .models import HistGBM

UPLIFT_FEATURES = ["recency", "log_history", "mens", "womens", "newbie", "zip_urban", "zip_suburban",
                   "zip_rural", "channel_web", "channel_phone", "channel_multichannel"]


def prepare_hillstrom(df: pd.DataFrame, cfg: UpliftConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows in the two configured arms -> (X, T, Y). Unknown zip/channel values become all-zero dummies."""
    d = df.loc[df["segment"].isin([cfg.treatment_arm, cfg.control_arm])]
    zipc = d["zip_code"].astype("string").str.lower()
    ch = d["channel"].astype("string").str.lower()
    X = np.column_stack([
        d["recency"].to_numpy(float), np.log1p(d["history"].to_numpy(float)), d["mens"].to_numpy(float),
        d["womens"].to_numpy(float), d["newbie"].to_numpy(float),
        (zipc == "urban").to_numpy(float), zipc.isin(["surburban", "suburban"]).to_numpy(float),
        (zipc == "rural").to_numpy(float), (ch == "web").to_numpy(float), (ch == "phone").to_numpy(float),
        (ch == "multichannel").to_numpy(float)])
    T = (d["segment"] == cfg.treatment_arm).to_numpy(int)
    Y = d[cfg.outcome].to_numpy(float)
    return X, T, Y


def stratified_holdout(T: np.ndarray, share: float, seed: int) -> np.ndarray:
    """Boolean holdout mask, stratified by treatment so both arms keep their ratio."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(T), dtype=bool)
    for t in (0, 1):
        idx = np.flatnonzero(T == t)
        k = int(round(share * len(idx)))
        mask[rng.choice(idx, k, replace=False)] = True
    return mask


def _gbm(cfg: UpliftConfig, seed: int, loss: str = "logistic") -> HistGBM:
    g = cfg.gbm
    return HistGBM(GBMConfig(n_trees=g.n_trees, learning_rate=g.learning_rate, max_depth=g.max_depth,
                             min_leaf=g.min_leaf, l2=g.l2, subsample=g.subsample, n_bins=g.n_bins),
                   seed=seed, loss=loss)


class TLearner:
    """Separate outcome models per arm; tau(x) = mu1(x) - mu0(x)."""

    def __init__(self, cfg: UpliftConfig):
        self.cfg = cfg
        self.mu0 = _gbm(cfg, cfg.seed)
        self.mu1 = _gbm(cfg, cfg.seed + 1)

    def fit(self, X: np.ndarray, T: np.ndarray, Y: np.ndarray) -> TLearner:
        self.mu0.fit(X[T == 0], Y[T == 0])
        self.mu1.fit(X[T == 1], Y[T == 1])
        return self

    def control_response(self, X: np.ndarray) -> np.ndarray:
        return self.mu0.predict_proba(X)

    def effect(self, X: np.ndarray) -> np.ndarray:
        return self.mu1.predict_proba(X) - self.mu0.predict_proba(X)


class XLearner:
    """Kunzel et al. (2019): impute individual effects with the other arm's model, regress them on X, and
    blend the two effect models with the (known, randomized) propensity e: tau = e*tau0 + (1-e)*tau1."""

    def __init__(self, cfg: UpliftConfig):
        self.cfg = cfg
        self.t = TLearner(cfg)
        self.tau0 = _gbm(cfg, cfg.seed + 2, "squared")
        self.tau1 = _gbm(cfg, cfg.seed + 3, "squared")
        self.e = 0.5

    def fit(self, X: np.ndarray, T: np.ndarray, Y: np.ndarray) -> XLearner:
        self.t.fit(X, T, Y)
        self.e = float(T.mean())
        X1, X0 = X[T == 1], X[T == 0]
        d1 = Y[T == 1] - self.t.mu0.predict_proba(X1)
        d0 = self.t.mu1.predict_proba(X0) - Y[T == 0]
        self.tau1.fit(X1, d1)
        self.tau0.fit(X0, d0)
        return self

    def control_response(self, X: np.ndarray) -> np.ndarray:
        return self.t.control_response(X)

    def effect(self, X: np.ndarray) -> np.ndarray:
        return self.e * self.tau0.predict_proba(X) + (1 - self.e) * self.tau1.predict_proba(X)


def qini_curve(score: np.ndarray, T: np.ndarray, Y: np.ndarray, n_points: int = 50) -> dict:
    """Qini curve Q(k) = Y_t(k) - Y_c(k) * N_t(k) / N_c(k) over the top-k by score, plus the uplift curve
    (difference in response rates times k) and the area between Qini and the random line, per customer."""
    order = np.argsort(-np.asarray(score, float), kind="mergesort")
    t, y = np.asarray(T)[order], np.asarray(Y, float)[order]
    nt, nc = np.cumsum(t), np.cumsum(1 - t)
    yt, yc = np.cumsum(y * t), np.cumsum(y * (1 - t))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(nc > 0, yt - yc * nt / np.maximum(nc, 1), 0.0)
        rate_gap = yt / np.maximum(nt, 1) - yc / np.maximum(nc, 1)
        up = np.where((nt > 0) & (nc > 0), rate_gap * np.arange(1, len(t) + 1), 0.0)
    n = len(t)
    q = np.r_[0.0, q]
    up = np.r_[0.0, up]
    ks = np.unique(np.linspace(0, n, n_points + 1).astype(int))
    rand = q[-1] * np.arange(n + 1) / n
    gap = q - rand
    area = float((gap.sum() - 0.5 * (gap[0] + gap[-1])) / n / n)  # trapezoid rule, per customer
    return {"frac": (ks / n).tolist(), "qini": q[ks].tolist(), "uplift": up[ks].tolist(),
            "random": rand[ks].tolist(), "qini_coefficient": area, "total_incremental": float(q[-1])}


def targeted_uplift(score: np.ndarray, T: np.ndarray, Y: np.ndarray, frac: float) -> float:
    """Difference in mean outcome (treated - control) within the top `frac` by score."""
    k = max(2, int(round(frac * len(T))))
    sel = np.argsort(-np.asarray(score, float), kind="mergesort")[:k]
    t, y = np.asarray(T)[sel], np.asarray(Y, float)[sel]
    if t.sum() == 0 or (1 - t).sum() == 0:
        return float("nan")
    return float(y[t == 1].mean() - y[t == 0].mean())


def policy_comparison(policies: dict[str, np.ndarray], T: np.ndarray, Y: np.ndarray, frac: float,
                      n_boot: int, seed: int, population: int, alpha: float = 0.05) -> dict:
    """Incremental outcomes per 1,000 contacted and for `population` customers under a budget of `frac`,
    for each targeting score, with stratified bootstrap CIs and paired differences vs 'risk'."""
    rng = np.random.default_rng(seed)
    T = np.asarray(T)
    Y = np.asarray(Y, float)
    point = {k: targeted_uplift(s, T, Y, frac) for k, s in policies.items()}
    ate = float(Y[T == 1].mean() - Y[T == 0].mean())
    i1, i0 = np.flatnonzero(T == 1), np.flatnonzero(T == 0)
    boots = {k: [] for k in policies}
    for _ in range(n_boot):
        idx = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
        for k, s in policies.items():
            boots[k].append(targeted_uplift(s[idx], T[idx], Y[idx], frac))
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    contacted = int(round(frac * population))
    rows = {}
    for k in policies:
        b = np.asarray(boots[k])
        rows[k] = {"uplift_in_targeted": point[k], "ci_low": float(np.nanpercentile(b, lo)),
                   "ci_high": float(np.nanpercentile(b, hi)),
                   "incremental_per_1000_contacted": 1000 * point[k],
                   "incremental_for_population": point[k] * contacted}
        if "risk" in policies and k != "risk":
            d = b - np.asarray(boots["risk"])
            rows[k]["diff_vs_risk"] = {"mean": float(np.nanmean(d)), "ci_low": float(np.nanpercentile(d, lo)),
                                       "ci_high": float(np.nanpercentile(d, hi))}
    return {"budget_frac": frac, "population": population, "contacted": contacted, "ate": ate,
            "target_all_incremental": ate * population, "policies": rows}


def rank_overlap(a: np.ndarray, b: np.ndarray, frac: float) -> dict:
    """Spearman rank correlation and the share of the top-frac set that two scores have in common."""
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    rho = float(np.corrcoef(ra, rb)[0, 1])
    k = max(1, int(round(frac * len(a))))
    sa = set(np.argsort(-a, kind="mergesort")[:k].tolist())
    sb = set(np.argsort(-b, kind="mergesort")[:k].tolist())
    return {"spearman": rho, "top_set_overlap": len(sa & sb) / k}


def run_uplift(df: pd.DataFrame, cfg: UpliftConfig) -> dict:
    """Fit T- and X-learners on the training half, evaluate everything on the randomized holdout."""
    X, T, Y = prepare_hillstrom(df, cfg)
    hold = stratified_holdout(T, cfg.holdout_share, cfg.seed)
    tl = TLearner(cfg).fit(X[~hold], T[~hold], Y[~hold])
    xl = XLearner(cfg).fit(X[~hold], T[~hold], Y[~hold])
    Xh, Th, Yh = X[hold], T[hold], Y[hold]
    tau_t, tau_x = tl.effect(Xh), xl.effect(Xh)
    risk = 1 - tl.control_response(Xh)  # likely NOT to visit without the email: the "at-risk" ranking
    rng = np.random.default_rng(cfg.seed + 99)
    policies = {"risk": risk, "t_learner": tau_t, "x_learner": tau_x, "random": rng.random(len(Th))}
    curves = {k: qini_curve(v, Th, Yh) for k, v in policies.items()}
    pol = policy_comparison(policies, Th, Yh, cfg.budget_frac, cfg.n_boot, cfg.seed, population=len(T))
    # response by decile of the risk score: is the email effect concentrated among the "at-risk"?
    dec = np.minimum((np.argsort(np.argsort(-risk)) * 10) // len(risk), 9)
    by_decile = []
    for d in range(10):
        m = dec == d
        t, y = Th[m], Yh[m]
        by_decile.append({"risk_decile": d + 1, "n": int(m.sum()), "control_rate": float(y[t == 0].mean()),
                          "uplift": float(y[t == 1].mean() - y[t == 0].mean())})
    return {"n_train": int((~hold).sum()), "n_holdout": int(hold.sum()), "treated_share": float(T.mean()),
            "outcome": cfg.outcome, "arms": [cfg.treatment_arm, cfg.control_arm],
            "ate_holdout": float(Yh[Th == 1].mean() - Yh[Th == 0].mean()),
            "qini": curves, "policy": pol, "risk_vs_uplift": rank_overlap(risk, tau_x, cfg.budget_frac),
            "uplift_by_risk_decile": by_decile,
            "mean_tau_x": float(tau_x.mean()), "mean_tau_t": float(tau_t.mean())}
