"""Turn estimates and diagnostics into a rollout recommendation. Never auto-executes policy."""
from __future__ import annotations

from .config import DecisionConfig

ROLL_OUT = "ROLL_OUT"
DO_NOT_ROLL_OUT = "DO_NOT_ROLL_OUT"
INCONCLUSIVE = "INCONCLUSIVE"
HOLD_DESIGN_FAILED = "HOLD_DESIGN_FAILED"


def recommend(overall: dict, gates: dict, cfg: DecisionConfig) -> dict:
    failed = [name for name, ok in gates.items() if ok is False]
    if failed:
        return {"decision": HOLD_DESIGN_FAILED, "failed_gates": failed,
                "reason": "Identification checks failed; the estimate is not decision-grade."}
    sign = -1.0 if cfg.direction == "lower_is_better" else 1.0
    est = sign * overall["estimate"]
    lo = min(sign * overall["ci_low"], sign * overall["ci_high"])
    hi = max(sign * overall["ci_low"], sign * overall["ci_high"])
    if lo > 0 and est >= cfg.min_practical_effect:
        return {"decision": ROLL_OUT, "failed_gates": [],
                "reason": "Interval excludes zero in the favourable direction and the point "
                          "estimate clears the practical threshold."}
    if hi < 0:
        return {"decision": DO_NOT_ROLL_OUT, "failed_gates": [],
                "reason": "Interval excludes zero in the harmful direction."}
    return {"decision": INCONCLUSIVE, "failed_gates": [],
            "reason": "Interval includes zero or the effect is below the practical threshold."}


def recommend_by_group(groups: dict, gates: dict, cfg: DecisionConfig) -> dict:
    """Apply the same rule to each segment or cohort estimate. Design gates are shared: a failed
    design blocks every group. Groups without an estimate are INCONCLUSIVE."""
    out = {}
    for name, est in groups.items():
        if not est or "error" in est or est.get("ci_low") is None:
            out[str(name)] = {"decision": INCONCLUSIVE, "failed_gates": [],
                              "reason": "No estimable effect for this group."}
        else:
            out[str(name)] = recommend(est, gates, cfg)
    return out
