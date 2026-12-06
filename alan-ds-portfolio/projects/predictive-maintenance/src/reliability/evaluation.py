"""Evaluation: ranking, alert-budget and cost metrics, RUL scores, event-level and bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd


def pr_curve(score, y) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision, recall and thresholds for every distinct score (descending)."""
    s = np.asarray(score, float)
    y = np.asarray(y, float)
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    distinct = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[distinct]
    fp = (distinct + 1) - tp
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(y.sum(), 1)
    return precision, recall, s[distinct]


def average_precision(score, y) -> float:
    """PR-AUC as average precision: sum over thresholds of (R_k - R_{k-1}) * P_k (sklearn definition)."""
    if np.sum(y) == 0:
        return float("nan")
    p, r, _ = pr_curve(score, y)
    return float(np.sum(np.diff(np.r_[0.0, r]) * p))


def roc_auc(score, y) -> float:
    """Mann-Whitney AUC with average ranks for ties."""
    s = np.asarray(score, float)
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = pd.Series(s).rank(method="average").to_numpy()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def precision_recall_at_k(score, y, k: int) -> tuple[float, float]:
    """Precision and recall when only the top-k scored items can be inspected (alert budget)."""
    y = np.asarray(y, float)
    k = int(min(max(k, 1), len(y)))
    top = np.argsort(-np.asarray(score, float), kind="stable")[:k]
    hits = y[top].sum()
    return float(hits / k), float(hits / max(y.sum(), 1))


def expected_cost(alert, y, c_miss: float, c_insp: float) -> float:
    """Cost = c_miss * missed failures + c_insp * inspections (every alert is inspected)."""
    alert = np.asarray(alert, bool)
    y = np.asarray(y, bool)
    return float(c_miss * np.sum(~alert & y) + c_insp * np.sum(alert))


def cost_optimal_threshold(p, y, c_miss: float, c_insp: float) -> dict:
    """Pick the probability threshold that minimises realised cost on a (calibration) sample.

    Also returns the Bayes threshold c_insp / c_miss, which is optimal if p is calibrated.
    """
    p = np.asarray(p, float)
    cands = np.unique(np.r_[p, 1.0 + 1e-9])
    costs = np.array([expected_cost(p >= t, y, c_miss, c_insp) for t in cands])
    best = int(np.argmin(costs))
    return {"threshold": float(cands[best]), "cost": float(costs[best]),
            "bayes_threshold": float(c_insp / c_miss)}


def confusion_at(p, y, thr: float) -> dict:
    a = np.asarray(p, float) >= thr
    y = np.asarray(y, bool)
    tp, fp, fn = int(np.sum(a & y)), int(np.sum(a & ~y)), int(np.sum(~a & y))
    return {"threshold": float(thr), "alerts": int(a.sum()), "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)}


def rmse(pred, truth) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred, float) - np.asarray(truth, float)) ** 2)))


def phm08_score(pred, truth) -> float:
    """PHM08 asymmetric score: late predictions (d > 0) are penalised more (exp(d/10) vs exp(-d/13))."""
    d = np.asarray(pred, float) - np.asarray(truth, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def event_level(frame: pd.DataFrame, alert_rul: float, lead_time: int, false_alarm_rul: float) -> dict:
    """Event-level alerting evaluation on run-to-failure engines.

    `frame` has unit, cycle, rul_raw (true cycles to failure) and pred (predicted RUL) for EVERY cycle.
    An alert is active when pred <= alert_rul. Per engine: the first alert cycle gives the lead time
    (true RUL at that cycle). A failure is caught if lead time >= `lead_time`. Alert cycles while the true
    RUL is still > `false_alarm_rul` are false alarms, reported per engine-cycle.
    """
    f = frame.sort_values(["unit", "cycle"])
    active = f["pred"].to_numpy() <= alert_rul
    f = f.assign(active=active)
    rows = []
    for u, g in f.groupby("unit", sort=True):
        fired = g[g["active"]]
        lead = int(fired["rul_raw"].iloc[0]) if len(fired) else None
        rows.append({"unit": int(u), "lead_time": lead,
                     "caught": bool(lead is not None and lead >= lead_time),
                     "false_alarm_cycles": int((g["active"] & (g["rul_raw"] > false_alarm_rul)).sum()),
                     "cycles": int(len(g))})
    per = pd.DataFrame(rows)
    leads = per["lead_time"].dropna().astype(float)
    return {
        "engines": int(len(per)),
        "recall_at_lead": float(per["caught"].mean()),
        "engines_never_alerted": int(per["lead_time"].isna().sum()),
        "median_lead_time": float(leads.median()) if len(leads) else None,
        "false_alarms_per_engine_cycle": float(per["false_alarm_cycles"].sum() / per["cycles"].sum()),
        "engines_with_false_alarm": int((per["false_alarm_cycles"] > 0).sum()),
        "per_engine": per,
    }


def bootstrap_ci(fn, arrays: list[np.ndarray], n_boot: int, seed: int, alpha: float = 0.05,
                 groups: np.ndarray | None = None) -> dict:
    """Percentile bootstrap CI for fn(*arrays). With `groups`, resample whole groups (e.g. engines)."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    point = float(fn(*arrays))
    n = len(arrays[0])
    stats = []
    if groups is not None:
        groups = np.asarray(groups)
        uniq = np.unique(groups)
        members = [np.flatnonzero(groups == g) for g in uniq]
    for _ in range(n_boot):
        if groups is None:
            idx = rng.integers(0, n, n)
        else:
            pick = rng.integers(0, len(uniq), len(uniq))
            idx = np.concatenate([members[i] for i in pick])
        v = fn(*[a[idx] for a in arrays])
        if np.isfinite(v):
            stats.append(v)
    if not stats:
        return {"estimate": point, "ci_low": None, "ci_high": None, "n_boot": 0}
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return {"estimate": point, "ci_low": float(lo), "ci_high": float(hi), "n_boot": len(stats)}
