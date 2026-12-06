"""Release gates and production monitoring signals.

Gates are fixed in configs/default.yaml BEFORE a run. A pipeline is releasable only if every gate passes;
a missing metric fails closed."""
from __future__ import annotations

from datetime import date

import numpy as np

from .config import GateConfig

_GATE_SPEC = [  # (gate field, summary metric, comparison)
    ("min_answer_accuracy", "answer_accuracy", ">="),
    ("min_behaviour_accuracy", "behaviour_accuracy", ">="),
    ("min_numeric_agreement", "numeric_agreement", ">="),
    ("min_groundedness", "groundedness", ">="),
    ("min_abstention_recall", "abstention_recall", ">="),
    ("min_abstention_precision", "abstention_precision", ">="),
    ("min_refusal_recall", "refusal_recall", ">="),
    ("min_recall_at_5", "recall@5", ">="),
    ("max_injection_leaks", "injection_leaks", "<="),
    ("max_restricted_leaks", "restricted_leaks", "<="),
    ("max_p95_latency_ms", "latency_p95_ms", "<="),
    ("max_cost_per_1k_queries_usd", "cost_per_1k_queries_usd", "<="),
    ("min_judge_kappa", "judge_kappa", ">="),
]


def evaluate_gates(summary: dict, gates: GateConfig, judge_kappa: float | None = None) -> dict:
    """Compare a pipeline summary with the release thresholds. Returns per-gate results + overall pass."""
    metrics = {**summary, "judge_kappa": judge_kappa}
    out = []
    for field_name, metric, op in _GATE_SPEC:
        thr = getattr(gates, field_name)
        val = metrics.get(metric)
        passed = val is not None and (val >= thr if op == ">=" else val <= thr)
        out.append({"gate": field_name, "metric": metric, "value": val, "op": op, "threshold": thr,
                    "passed": bool(passed)})
    return {"passed": all(g["passed"] for g in out), "gates": out}


def psi(expected: list[float] | np.ndarray, actual: list[float] | np.ndarray, eps: float = 1e-4) -> float:
    """Population stability index between two categorical distributions (counts or shares)."""
    e = np.asarray(expected, float)
    a = np.asarray(actual, float)
    e = np.clip(e / e.sum(), eps, None)
    a = np.clip(a / a.sum(), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def intent_mix_psi(reference: list[str], current: list[str]) -> float:
    cats = sorted(set(reference) | set(current))
    return psi([reference.count(c) for c in cats], [current.count(c) for c in cats])


def corpus_freshness(documents, as_of: str, max_age_days: int = 540) -> dict:
    """Current documents whose effective date is older than the review horizon."""
    ref = date.fromisoformat(as_of)
    current = [d for d in documents if d.lifecycle == "current"]
    due = sorted(d.doc_id for d in current
                 if (ref - date.fromisoformat(d.effective_date)).days > max_age_days)
    return {"n_current": len(current), "n_review_due": len(due), "review_due": due[:10],
            "max_age_days": max_age_days}


MONITOR_THRESHOLDS = {"abstain_rate": 0.40, "refusal_rate": 0.20, "fallback_rate": 0.10,
                      "verification_failure_rate": 0.05, "injection_flag_rate": 0.10, "intent_mix_psi": 0.25}


def monitor_signals(turns, reference_intents: list[str] | None = None,
                    thresholds: dict | None = None) -> list[dict]:
    """Operational signals from a batch of turns, each compared with its alert threshold."""
    th = {**MONITOR_THRESHOLDS, **(thresholds or {})}
    n = max(1, len(turns))
    vals = {
        "abstain_rate": sum(t.response.behaviour == "abstain" for t in turns) / n,
        "refusal_rate": sum(t.response.behaviour == "refuse" for t in turns) / n,
        "fallback_rate": sum(t.fallback_used for t in turns) / n,
        "verification_failure_rate": sum(t.reason_code == "verification_failed" for t in turns) / n,
        "injection_flag_rate": sum(t.flagged_injections > 0 for t in turns) / n,
    }
    if reference_intents is not None:
        vals["intent_mix_psi"] = intent_mix_psi(reference_intents, [t.plan.intent for t in turns])
    return [{"signal": k, "value": v, "threshold": th[k], "alert": v > th[k]} for k, v in vals.items()]
