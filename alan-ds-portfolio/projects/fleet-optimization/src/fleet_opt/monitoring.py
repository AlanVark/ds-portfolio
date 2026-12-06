"""Run-level monitoring: solver health, service risk, utilisation and demand-input drift between runs."""
from __future__ import annotations

import numpy as np

from .config import DecisionConfig


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index of `actual` against `expected` (quantile bins of expected)."""
    expected = np.asarray(expected, float)
    actual = np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if edges.size < 3:
        return 0.0
    e = np.histogram(np.clip(expected, edges[0], edges[-1]), edges)[0] / expected.size
    a = np.histogram(np.clip(actual, edges[0], edges[-1]), edges)[0] / actual.size
    e, a = np.maximum(e, 1e-6), np.maximum(a, 1e-6)
    return float(np.sum((a - e) * np.log(a / e)))


def demand_input_drift(prev_p50: dict[str, float], cur_p50: dict[str, float],
                       threshold: float = 0.2) -> list[str]:
    """Zones whose P50 forecast moved more than `threshold` (relative) since the previous run."""
    out = []
    for z, v in cur_p50.items():
        p = prev_p50.get(z)
        if p is None:
            out.append(f"new zone '{z}' (no previous forecast)")
        elif p > 0 and abs(v - p) / p > threshold:
            out.append(f"zone '{z}' P50 moved {100 * (v - p) / p:+.0f}% vs previous run")
    for z in prev_p50:
        if z not in cur_p50:
            out.append(f"zone '{z}' disappeared from the input")
    return out


def plan_alerts(rec: dict, stress: list[dict], dc: DecisionConfig) -> list[dict]:
    """Alerts with severity for the run summary (page on 'critical', review on 'warn')."""
    alerts = []
    if rec["status"] == "FALLBACK_HEURISTIC":
        alerts.append({"severity": "critical", "signal": "fallback_used",
                       "detail": "greedy fallback returned"})
    gap = rec["solver"].get("gap")
    if rec["status"] == "FEASIBLE_TIMEOUT":
        sev = "critical" if gap is None or gap > dc.max_gap_for_recommendation else "warn"
        alerts.append({"severity": sev, "signal": "solver_gap", "detail": f"gap {gap}"})
    ev = rec["objective_breakdown"]
    if ev["service_level"] < dc.target_service_level:
        alerts.append({"severity": "warn", "signal": "service_level",
                       "detail": f"{ev['service_level']:.4f} < target {dc.target_service_level}"})
    if ev["utilization"] > dc.max_utilization_warn:
        alerts.append({"severity": "warn", "signal": "utilization", "detail": f"{ev['utilization']:.2f}"})
    for row in stress:
        if row["case"] != "baseline" and row["service_level"] < dc.target_service_level - 0.05:
            alerts.append({"severity": "info", "signal": "stress_service_level",
                           "detail": f"{row['case']}: {row['service_level']:.3f}"})
    return alerts
