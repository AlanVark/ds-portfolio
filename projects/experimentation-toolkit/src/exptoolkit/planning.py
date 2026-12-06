"""Preregistration-style plan: sample size, MDE, duration and the analysis plan from an experiment config."""
from __future__ import annotations

import math

import numpy as np

from .config import ExperimentConfig
from .design import (
    design_effect,
    mde_two_means,
    mde_two_proportions,
    sample_size_two_means,
    sample_size_two_proportions,
    sample_size_two_rates,
)
from .distributions import norm_ppf
from .selector import select_all
from .sequential import group_sequential_bounds


def _pl_gs_inflation(z_bounds, info_times, power: float, alpha: float, reps: int = 20000,
                     seed: int = 0) -> float:
    """Max-sample inflation factor of a group-sequential design versus a fixed design (simulated).

    Finds the drift giving the target power with the sequential boundaries (common random numbers)
    and returns (drift_seq / drift_fixed)^2.
    """
    t = np.asarray(info_times, float)
    rng = np.random.default_rng(seed)
    inc = rng.normal(0, 1, (reps, t.size)) * np.sqrt(np.diff(np.r_[0.0, t]))
    w = np.cumsum(inc, 1)
    b = np.asarray(z_bounds, float)

    def pw(theta):
        z = (w + theta * t) / np.sqrt(t)
        return float((np.abs(z) > b).any(1).mean())

    lo, hi = 0.0, 10.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if pw(mid) < power else (lo, mid)
    fixed = norm_ppf(1 - alpha / 2) + norm_ppf(power)
    return (hi / fixed) ** 2


def _pl_mde(exp: ExperimentConfig, n_control: float, alpha: float, deff: float, ratio: float) -> float:
    pm = exp.primary_metric
    n_eff = n_control / deff
    if pm.type == "binary":
        return mde_two_proportions(n_eff, pm.baseline_rate, alpha, exp.power)
    if pm.type == "count":
        za, zb = norm_ppf(1 - alpha / 2), norm_ppf(exp.power)
        rr = math.exp((za + zb) * math.sqrt((2 / pm.baseline_mean) / n_eff))
        return pm.baseline_mean * (rr - 1)
    return mde_two_means(n_eff, pm.baseline_sd, alpha, exp.power, ratio)


def build_plan(exp: ExperimentConfig) -> dict:
    """Compute the numbers a preregistration needs and the selector's analysis plan."""
    recs = select_all(exp)
    n_family = (len(exp.arms) - 1) * (1 + len(exp.secondary_metrics))
    alpha_plan = exp.alpha / n_family  # Bonferroni bound: Holm can only do better
    ctrl_i = exp.arms.index(exp.control_arm)
    ctrl_share = exp.allocation[ctrl_i]
    min_t_share = min(s for i, s in enumerate(exp.allocation) if i != ctrl_i)
    ratio = min_t_share / ctrl_share
    pm = exp.primary_metric
    if pm.type == "binary":
        n_c = sample_size_two_proportions(pm.baseline_rate, exp.mde, alpha_plan, exp.power)
        n_c = math.ceil(n_c * (1 + 1 / ratio) / 2)  # unequal allocation: hold total variance fixed
    elif pm.type == "count":
        n_c = sample_size_two_rates(pm.baseline_mean, (pm.baseline_mean + exp.mde) / pm.baseline_mean,
                                    alpha_plan, exp.power)
    else:
        n_c = sample_size_two_means(exp.mde, pm.baseline_sd, alpha_plan, exp.power, ratio)
    deff = 1.0
    if exp.clustered and exp.expected_cluster_size and exp.icc is not None:
        deff = design_effect(exp.expected_cluster_size, exp.icc)
    n_c = math.ceil(n_c * deff)
    seq = None
    if exp.stopping_rule.type == "group_sequential":
        seq = group_sequential_bounds(exp.stopping_rule.looks, alpha_plan, exp.stopping_rule.spending)
        infl = _pl_gs_inflation(seq["z_bounds"], seq["info_times"], exp.power, alpha_plan)
        seq["max_sample_inflation"] = infl
        n_c = math.ceil(n_c * infl)
    per_arm = {arm: math.ceil(n_c * s / ctrl_share) for arm, s in zip(exp.arms, exp.allocation)}
    total = sum(per_arm.values())
    days_needed = math.ceil(total / exp.daily_eligible_units)
    days = max(exp.min_runtime_days, days_needed)
    feasible = days <= exp.max_runtime_days
    mde_by_days = []
    for d in sorted({7, 14, 28, exp.max_runtime_days, days}):
        n_ctrl_d = exp.daily_eligible_units * d * ctrl_share
        infl = seq["max_sample_inflation"] if seq else 1.0
        mde_by_days.append({"days": d, "n_control": int(n_ctrl_d),
                            "mde": _pl_mde(exp, n_ctrl_d / infl, alpha_plan, deff, ratio)})
    return {"experiment": exp.model_dump(mode="json"), "family_size": n_family,
            "alpha_per_comparison_for_sizing": alpha_plan, "design_effect": deff,
            "n_per_arm": per_arm, "n_total": total, "runtime_days": days,
            "runtime_days_from_sample_size": days_needed, "feasible_within_max_runtime": feasible,
            "mde_by_runtime": mde_by_days, "sequential": seq,
            "selector": [r.as_dict() for r in recs],
            "refused": any(r.status == "refuse" for r in recs)}


def _pl_fmt_mde(v: float, mtype: str) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{100 * v:.2f} pp" if mtype == "binary" else f"{v:,.4g}"


def render_plan_markdown(plan: dict) -> str:
    """Markdown preregistration document."""
    e = plan["experiment"]
    pm = e["primary_metric"]
    lines = [f"# Pre-registration: {e['name']}", "",
             "_Generated by `exptoolkit plan` from a validated config. Fill in nothing by hand: change the "
             "config and regenerate._", "",
             "## 1. Hypothesis and estimand", "", f"* Hypothesis: {e['hypothesis']}",
             f"* Estimand: `{e['estimand']}` of **{pm['name']}** ({pm['type']}), intention-to-treat: every "
             "randomized unit is analysed in its assigned arm.",
             f"* Randomization unit: **{e['randomization_unit']}**; analysis unit: **{e['analysis_unit']}**.",
             f"* Eligibility: {e['eligibility']}",
             "* Arms and allocation: " + ", ".join(f"{a} {s:.0%}" for a, s in zip(e["arms"], e["allocation"]))
             + f" (control: {e['control_arm']}).", "",
             "## 2. Sample size, power and duration", "",
             f"* alpha = {e['alpha']} two-sided, power = {e['power']}, "
             f"MDE = {_pl_fmt_mde(e['mde'], pm['type'])} (absolute).",
             f"* Confirmatory family: {plan['family_size']} comparison(s), "
             f"{e['multiple_testing']} adjustment; sized at alpha/{plan['family_size']} = "
             f"{plan['alpha_per_comparison_for_sizing']:.4f} (Bonferroni bound, conservative for Holm).",
             f"* Cluster design effect: {plan['design_effect']:.3f}."]
    if plan["sequential"]:
        s = plan["sequential"]
        lines.append(f"* Group-sequential: {s['looks']} looks, {s['spending']} spending; max-sample "
                     f"inflation {s['max_sample_inflation']:.3f}.")
    lines += ["", "| Arm | Required n |", "|---|---:|"]
    lines += [f"| {a} | {n:,} |" for a, n in plan["n_per_arm"].items()]
    feasible = ("yes" if plan["feasible_within_max_runtime"]
                else "NO - reduce scope or accept a larger MDE")
    lines += [f"| **Total** | **{plan['n_total']:,}** |", "",
              f"* Daily eligible units: {e['daily_eligible_units']:,} -> runtime "
              f"**{plan['runtime_days']} days** (sample size alone needs "
              f"{plan['runtime_days_from_sample_size']}; minimum {e['min_runtime_days']} days to cover "
              "a weekly cycle).",
              f"* Feasible within max runtime ({e['max_runtime_days']} days): **{feasible}**.",
              "", "MDE by runtime (same alpha, power and design effect):", "",
              "| Days | Control n | MDE |", "|---:|---:|---:|"]
    lines += [f"| {r['days']} | {r['n_control']:,} | {_pl_fmt_mde(r['mde'], pm['type'])} |"
              for r in plan["mde_by_runtime"]]
    lines += ["", "## 3. Analysis plan", ""]
    for r in plan["selector"]:
        head = f"* **{r['metric']}**: `{r['test'] or 'REFUSED'}` ({r['status']})"
        lines.append(head)
        lines += [f"  * {x}" for x in r["rationale"]]
        lines += [f"  * WARNING: {x}" for x in r["warnings"]]
        lines += [f"  * REFUSED: {x}" for x in r["refusals"]]
        if r["robustness_checks"]:
            lines.append(f"  * Robustness: {', '.join(r['robustness_checks'])}")
    if e["guardrails"]:
        lines += ["", "Guardrails (a breach blocks launch even if the primary metric wins):", ""]
        lines += [f"* {g['name']} ({g['type']}), tolerance {g['guardrail_tolerance']}"
                  for g in e["guardrails"]]
    if plan["sequential"]:
        s = plan["sequential"]
        lines += ["", "## 4. Stopping rule", "", "| Look | Information | z boundary | nominal p |",
                  "|---:|---:|---:|---:|"]
        lines += [f"| {i + 1} | {t:.2f} | {z:.3f} | {p:.5f} |"
                  for i, (t, z, p) in enumerate(zip(s["info_times"], s["z_bounds"], s["nominal_p"]))]
    else:
        lines += ["", "## 4. Stopping rule", "",
                  f"* `{e['stopping_rule']['type']}`: one analysis at the planned horizon; no early stopping "
                  "on efficacy. Interim dashboards may show guardrails only."]
    lines += ["", "## 5. Data quality gates (checked before any effect is read)", "",
              "* Sample ratio mismatch: chi-square goodness-of-fit on arm counts; p < 0.001 stops the "
              "readout.",
              "* Pre-period covariate balance (if CUPED is used): p < 0.001 flags broken randomization.",
              "* Missing outcomes: complete-case analysis; differential missingness > 2 pp across arms is "
              "flagged.",
              "", "## 6. Deviations", "",
              "Any change to metrics, tests, exclusions or runtime after launch is logged with a reason and "
              "reported next to the result. Null results are reported with their CIs."]
    if plan["refused"]:
        lines += ["", "> **The selector refused at least one planned analysis. "
                  "Fix the design before launch.**"]
    return "\n".join(lines) + "\n"
