"""Explanations: exact linear SHAP for the logistic model and a sampling (permutation) Shapley estimator for
any model, both on the log-odds scale, plus per-customer reason codes.

SHAP values describe how the MODEL's score moves with each feature relative to a background population.
They are associations learned from history, not causal effects: lowering a customer's recency by sending a
voucher will not necessarily lower their real churn probability by the attributed amount."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .models import LogisticIRLS

REASON_LABELS = {
    "recency_days": "days since last order", "tenure_days": "customer tenure (days)",
    "log_n_invoices": "lifetime orders", "log_n_invoices_90d": "orders in last 90 days",
    "log_n_invoices_365d": "orders in last 365 days", "log_spend_365d": "spend in last 365 days",
    "log_spend_90d": "spend in last 90 days", "log_spend_prev_90d": "spend 90-180 days ago",
    "spend_trend": "spend trend (last 90d vs previous 90d)", "log_avg_basket": "average basket value",
    "ipi_mean_days": "typical days between orders", "ipi_std_days": "irregularity of ordering",
    "log_recency_to_ipi": "overdue vs own order rhythm", "single_purchase": "only one order so far",
    "log_products_365d": "product variety", "log_lines_per_invoice": "lines per order",
    "return_rate_365d": "return rate", "q4_spend_share": "share of spend in Q4",
    "asof_month_sin": "season of snapshot", "asof_month_cos": "season of snapshot",
}


def linear_shap(model: LogisticIRLS, X: np.ndarray, background: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact interventional SHAP for a linear margin: phi_j = beta_j * (x_j - E_bg[x_j]) (raw units).
    Returns (phi, base_value) with phi.sum(1) + base_value == margin(X)."""
    beta = model.coef / model.scale
    mu = np.asarray(background, float).mean(axis=0)
    phi = (np.asarray(X, float) - mu) * beta
    base = float(model.intercept + ((mu - model.mean) / model.scale) @ model.coef)
    return phi, base


def sampling_shap(f: Callable[[np.ndarray], np.ndarray], X: np.ndarray, background: np.ndarray,
                  n_perm: int, seed: int = 0, chunk: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Permutation-sampling Shapley values (Strumbelj & Kononenko 2014) for model output f.

    For each instance and each of n_perm draws: a random feature order and a background row z (background
    rows are cycled so each is used equally often). Features are switched from z to x in that order and the
    change in f is credited to the switched feature. Returns (phi, base) where base[i] is the mean f over
    the background rows used for instance i, so phi.sum(1) + base == f(X) exactly (efficiency)."""
    X = np.asarray(X, float)
    B = np.asarray(background, float)
    n, F = X.shape
    rng = np.random.default_rng(seed)
    phi = np.zeros((n, F))
    base = np.zeros(n)
    for s in range(0, n, chunk):
        xs = X[s:s + chunk]
        c = len(xs)
        perms = np.argsort(rng.random((c, n_perm, F)), axis=2)
        zi = (np.arange(n_perm)[None, :] + rng.integers(0, len(B), (c, 1))) % len(B)
        z = B[zi]  # (c, M, F)
        H = np.repeat(z[:, :, None, :], F + 1, axis=2)  # (c, M, F+1, F)
        # mask[k, j] = feature j already switched after k steps
        rank = np.argsort(perms, axis=2)  # position of each feature in the order
        steps = np.arange(F + 1)[None, None, :, None]
        switched = rank[:, :, None, :] < steps
        H = np.where(switched, xs[:, None, None, :], H)
        out = f(H.reshape(-1, F)).reshape(c, n_perm, F + 1)
        delta = np.diff(out, axis=2)  # change when the feature at order position k is switched
        contrib = np.zeros((c, n_perm, F))
        np.put_along_axis(contrib, perms, delta, axis=2)
        phi[s:s + c] = contrib.mean(axis=1)
        base[s:s + c] = out[:, :, 0].mean(axis=1)
    return phi, base


def global_importance(phi: np.ndarray, names: list[str]) -> list[dict]:
    """Mean |SHAP| per feature, descending."""
    imp = np.abs(phi).mean(axis=0)
    order = np.argsort(-imp)
    return [{"feature": names[j], "mean_abs_shap": float(imp[j])} for j in order]


def reason_codes(phi: np.ndarray, X: np.ndarray, names: list[str], k: int = 3,
                 exclude: tuple[str, ...] = ()) -> list[list[dict]]:
    """Top-k features pushing each customer's churn score UP (positive SHAP), with readable labels.
    Features in `exclude` (e.g. calendar terms, which nobody can act on) are skipped. Country one-hot
    columns are labelled by country; values are shown in model units."""
    out = []
    for i in range(len(phi)):
        order = [j for j in np.argsort(-phi[i]) if names[j] not in exclude]
        codes = []
        for j in order[:k]:
            if phi[i, j] <= 0:
                break
            nm = names[j]
            label = REASON_LABELS.get(nm, nm.replace("country_", "country group: "))
            codes.append({"feature": nm, "reason": label, "value": float(X[i, j]),
                          "shap_logodds": round(float(phi[i, j]), 4)})
        out.append(codes)
    return out
