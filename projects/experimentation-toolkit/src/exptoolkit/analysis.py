"""Analysis of a finished multi-arm experiment: SRM, effects with CIs, multiplicity, CUPED, heavy-tail
robustness, segment heterogeneity and business translation. Null results are reported like any other."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import Config, MetricColumn, MetricSpec
from .design import adjust_pvalues, benjamini_hochberg, cuped_effect, srm_check
from .distributions import chi2_sf
from .results import StatResult
from .selector import select_test
from .stattests import (
    bootstrap_diff,
    fisher_exact,
    mann_whitney_u,
    ols_fit,
    permutation_test,
    regression_test,
    student_t,
    two_proportion_z,
    welch_t,
    yuen_trimmed,
)

log = logging.getLogger("exptoolkit")


def _an_spec(cfg: Config, m: MetricColumn) -> MetricSpec:
    exp = cfg.experiment
    for s in [exp.primary_metric, *exp.secondary_metrics, *exp.guardrails]:
        if s.name == m.name:
            return s
    return MetricSpec(name=m.name, type=m.type, heavy_tailed=m.heavy_tailed)


def _an_run(test: str, yt: np.ndarray, yc: np.ndarray, alpha: float, seed: int, n_boot: int) -> StatResult:
    if test == "two_proportion_z":
        return two_proportion_z(int(yt.sum()), yt.size, int(yc.sum()), yc.size, alpha)
    if test == "fisher_exact":
        return fisher_exact([[yt.sum(), yt.size - yt.sum()], [yc.sum(), yc.size - yc.sum()]], alpha)
    if test == "welch_t":
        return welch_t(yt, yc, alpha)
    if test == "student_t":
        return student_t(yt, yc, alpha)
    if test == "mann_whitney_u":
        return mann_whitney_u(yt, yc, alpha)
    if test == "permutation":
        return permutation_test(yt, yc, n_boot, seed, alpha)
    if test == "ols_hc1":
        d = np.r_[np.ones(yt.size), np.zeros(yc.size)]
        return regression_test(np.r_[yt, yc], d, alpha=alpha)
    raise ValueError(f"test {test!r} is not wired for unit-level two-arm analysis")


def _an_profile(yt: np.ndarray, yc: np.ndarray, mtype: str) -> dict:
    prof = {"n_per_arm": int(min(yt.size, yc.size))}
    if mtype == "binary":
        pbar = (yt.sum() + yc.sum()) / (yt.size + yc.size)
        prof["min_expected_cell"] = float(min(yt.size, yc.size) * min(pbar, 1 - pbar))
    else:
        prof["variance_ratio"] = float(max(yt.var(), yc.var()) / max(min(yt.var(), yc.var()), 1e-300))
    return prof


def _an_effect_row(arm: str, metric: str, mtype: str, r: StatResult, yt, yc) -> dict:
    return {"arm": arm, "metric": metric, "metric_type": mtype, "test": r.test, "estimate": r.estimate,
            "ci_low": r.ci_low, "ci_high": r.ci_high, "p_value": r.p_value,
            "relative_lift": r.details.get("relative_lift"),
            "relative_ci_low": r.details.get("relative_ci_low"),
            "relative_ci_high": r.details.get("relative_ci_high"),
            "mean_treatment": float(np.mean(yt)), "mean_control": float(np.mean(yc)),
            "n_treatment": int(yt.size), "n_control": int(yc.size), "warnings": list(r.warnings)}


def _an_interaction(sub: pd.DataFrame, arm_col: str, arm: str, metric: str, seg_col: str) -> dict:
    """Joint Wald test (HC1) that the treatment effect is equal across segments."""
    levels = sorted(sub[seg_col].astype(str).unique())
    d = (sub[arm_col] == arm).to_numpy(float)
    segs = sub[seg_col].astype(str).to_numpy()
    dummies = [(segs == lv).astype(float) for lv in levels[1:]]
    x = np.column_stack([np.ones(len(sub)), d, *dummies, *[d * s for s in dummies]])
    fit = ols_fit(sub[metric].to_numpy(float), x, "HC1")
    k = len(dummies)
    idx = np.arange(2 + k, 2 + 2 * k)
    b = fit["beta"][idx]
    v = fit["cov"][np.ix_(idx, idx)]
    wald = float(b @ np.linalg.solve(v, b))
    return {"arm": arm, "metric": metric, "segments": levels, "wald_chi2": wald, "df": k,
            "p_value": float(chi2_sf(wald, k))}


def analyze_experiment(clean: pd.DataFrame, cfg: Config) -> dict:
    """Run the full planned analysis on cleaned unit-level data."""
    a = cfg.analysis
    arm_col, ctrl = a.arm_column, a.control_arm
    arms = [ctrl, *a.treatment_arms]
    alpha = a.alpha
    warnings: list[str] = []

    counts = [int((clean[arm_col] == arm).sum()) for arm in arms]
    srm = srm_check(counts, a.expected_shares, a.srm_p_threshold)
    srm["arms"] = arms
    if srm["srm_detected"]:
        warnings.append(f"SAMPLE RATIO MISMATCH (p = {srm['p_value']:.2g}): do not trust effects until the "
                        "assignment/logging fault is found")

    ctrl_df = clean.loc[clean[arm_col] == ctrl]
    effects, cuped, selections, robust = [], [], [], []
    for m in a.metrics:
        spec = _an_spec(cfg, m)
        yc = ctrl_df[m.name].to_numpy(float)
        for arm in a.treatment_arms:
            arm_df = clean.loc[clean[arm_col] == arm]
            yt = arm_df[m.name].to_numpy(float)
            rec = select_test(cfg.experiment, spec, _an_profile(yt, yc, m.type))
            selections.append({"arm": arm, **rec.as_dict()})
            if rec.status == "refuse":
                warnings.append(f"{arm}/{m.name}: analysis refused - {'; '.join(rec.refusals)}")
                continue
            r = _an_run(rec.test, yt, yc, alpha, a.seed, a.n_boot)
            effects.append(_an_effect_row(arm, m.name, m.type, r, yt, yc))
            if a.pre_covariate:
                xt = arm_df[a.pre_covariate].to_numpy(float)
                xc = ctrl_df[a.pre_covariate].to_numpy(float)
                cu = cuped_effect(yt, xt, yc, xc, alpha,
                                  covariate_is_pre_treatment=a.pre_covariate_is_pre_treatment)
                d = np.r_[np.ones(yt.size), np.zeros(yc.size)]
                reg = regression_test(np.r_[yt, yc], d, np.r_[xt, xc], cov_type="HC1", alpha=alpha,
                                      covariate_names=[a.pre_covariate])
                cuped.append({"arm": arm, "metric": m.name, "estimate": cu.estimate, "ci_low": cu.ci_low,
                              "ci_high": cu.ci_high, "p_value": cu.p_value,
                              "unadjusted_estimate": cu.details["unadjusted_estimate"],
                              "unadjusted_se": cu.details["unadjusted_se"], "adjusted_se": cu.details["se"],
                              "se_ratio": cu.details["se_ratio"],
                              "variance_reduction": cu.details["variance_reduction"],
                              "theta": cu.details["theta"], "ols_hc1_estimate": reg.estimate,
                              "ols_hc1_se": reg.details["coefficients"]["treatment"]["se"],
                              "balance_ok": cu.assumptions["pre_covariate_balanced"]["passed"]})
            if m.heavy_tailed:
                robust.append(_an_heavy_tail(arm, m.name, yt, yc, clean[m.name].to_numpy(float), cfg))

    for g in cfg.experiment.guardrails:
        if g.name not in clean.columns:
            warnings.append(f"guardrail '{g.name}' is in the plan but not recorded in the data: it cannot be "
                            "assessed, so a ship decision must not assume it is safe")

    if effects:
        p = np.array([e["p_value"] for e in effects], float)
        adj = adjust_pvalues(p, a.multiple_testing)
        bh = benjamini_hochberg(p)
        for e, pa, pb in zip(effects, adj, bh):
            e["p_adjusted"] = float(pa)
            e["p_bh"] = float(pb)
            e["significant_adjusted"] = bool(pa < alpha)

    segments = _an_segments(clean, cfg)
    business = [{"arm": e["arm"], "metric": e["metric"], "per_1000_customers": 1000 * e["estimate"],
                 "ci_low": 1000 * e["ci_low"], "ci_high": 1000 * e["ci_high"]} for e in effects]
    return {"srm": srm, "effects": effects, "cuped": cuped, "heavy_tail": robust, "segments": segments,
            "business_impact": business, "selector": selections, "warnings": warnings,
            "interpretation": _an_interpret(srm, effects, segments, cuped, cfg)}


def _an_heavy_tail(arm: str, metric: str, yt: np.ndarray, yc: np.ndarray, pooled: np.ndarray,
                   cfg: Config) -> dict:
    a = cfg.analysis
    pos = pooled[pooled > 0]
    cap = float(np.quantile(pos, a.cap_quantile)) if pos.size else float(np.quantile(pooled, a.cap_quantile))
    rows = []
    cap_binds = bool((pooled > cap).any())
    for label, r in (
        ("Welch t, raw mean", welch_t(yt, yc, a.alpha)),
        (f"Bootstrap mean (B={a.n_boot})", bootstrap_diff(yt, yc, "mean", a.n_boot, a.seed, a.alpha)),
        (f"Welch t, capped at pooled p{round(100 * a.cap_quantile)} of positive values (${cap:,.0f})",
         welch_t(np.minimum(yt, cap), np.minimum(yc, cap), a.alpha)),
        (f"Yuen {round(100 * a.trim)}% trimmed mean", yuen_trimmed(yt, yc, a.trim, a.alpha)),
    ):
        w = list(r.warnings)
        if label.startswith("Welch t, capped") and not cap_binds:
            w.append("cap does not bind (no value exceeds it, e.g. the outcome is already top-coded): this "
                     "row equals the raw Welch result and is not an independent robustness check")
        rows.append({"method": label, "test": r.test, "estimate": r.estimate, "ci_low": r.ci_low,
                     "ci_high": r.ci_high, "p_value": r.p_value, "warnings": w})
    share_pos = float((pooled > 0).mean())
    top = np.sort(pooled)[::-1]
    top_share = float(top[: max(1, int(0.001 * top.size))].sum() / max(top.sum(), 1e-300))
    return {"arm": arm, "metric": metric, "cap": cap, "share_nonzero": share_pos,
            "top_0_1pct_share_of_total": top_share, "methods": rows}


def _an_segments(clean: pd.DataFrame, cfg: Config) -> dict:
    a = cfg.analysis
    seg = a.segment_column
    if not seg or seg not in clean.columns or not a.segment_metrics:
        return {"effects": [], "interactions": [], "caveat": "no segment column"}
    rows = []
    levels = sorted(clean[seg].astype(str).unique())
    types = {m.name: m.type for m in a.metrics}
    for lv in levels:
        part = clean.loc[clean[seg].astype(str) == lv]
        yc_df = part.loc[part[a.arm_column] == a.control_arm]
        for arm in a.treatment_arms:
            yt_df = part.loc[part[a.arm_column] == arm]
            for met in a.segment_metrics:
                yt, yc = yt_df[met].to_numpy(float), yc_df[met].to_numpy(float)
                if yt.size < 2 or yc.size < 2:
                    continue
                if types[met] == "binary":
                    r = two_proportion_z(int(yt.sum()), yt.size, int(yc.sum()), yc.size, a.alpha)
                else:
                    r = welch_t(yt, yc, a.alpha)
                rows.append({"segment": lv, "arm": arm, "metric": met, "estimate": r.estimate,
                             "ci_low": r.ci_low, "ci_high": r.ci_high, "p_value": r.p_value,
                             "n_treatment": int(yt.size), "n_control": int(yc.size),
                             "warnings": list(r.warnings)})
    if rows:
        bh = benjamini_hochberg([r["p_value"] for r in rows])
        for r, q in zip(rows, bh):
            r["q_bh"] = float(q)
    inter = []
    if len(levels) > 1:
        for arm in a.treatment_arms:
            sub = clean.loc[clean[a.arm_column].isin([a.control_arm, arm])]
            for met in a.segment_metrics:
                inter.append(_an_interaction(sub, a.arm_column, arm, met, seg))
    return {"column": seg, "levels": levels, "effects": rows, "interactions": inter,
            "caveat": f"{len(rows)} exploratory segment comparisons, not in the confirmatory family: "
                      "BH q-values control the false discovery rate within this family only; treat "
                      "any segment finding as a hypothesis for a new test"}


def _an_fmt(v: float, metric_type: str) -> str:
    return f"{100 * v:+.2f} pp" if metric_type == "binary" else f"{v:+.3f}"


def _an_interpret(srm: dict, effects: list, segments: dict, cuped: list, cfg: Config) -> list[str]:
    a = cfg.analysis
    out = []
    if srm["srm_detected"]:
        out.append(f"Sample ratio mismatch detected (p = {srm['p_value']:.2g}); the effects below are "
                   "not trustworthy until it is explained.")
    else:
        out.append(f"No sample ratio mismatch (chi-square p = {srm['p_value']:.2f}); arm sizes match the "
                   "planned allocation.")
    level = round(100 * (1 - a.alpha))
    for e in effects:
        mt = e["metric_type"]
        ci = f"{level}% CI {_an_fmt(e['ci_low'], mt)} to {_an_fmt(e['ci_high'], mt)}"
        if e.get("significant_adjusted"):
            out.append(f"{e['arm']} changed {e['metric']} by {_an_fmt(e['estimate'], e['metric_type'])} "
                       f"({ci}; {a.multiple_testing}-adjusted p = {e['p_adjusted']:.2g}).")
        else:
            bound = max(abs(e["ci_low"]), abs(e["ci_high"]))
            out.append(f"{e['arm']}: no detectable effect on {e['metric']} after adjustment "
                       f"({_an_fmt(e['estimate'], e['metric_type'])}, {ci}); effects larger than "
                       f"{_an_fmt(bound, e['metric_type']).lstrip('+')} in magnitude are unlikely.")
    if cuped:
        vr = [c["variance_reduction"] for c in cuped]
        shift = max(abs(c["estimate"] - c["unadjusted_estimate"]) / c["unadjusted_se"] for c in cuped)
        out.append(f"CUPED with the pre-period covariate '{a.pre_covariate}' cut variance by "
                   f"{100 * min(vr):.1f}% to {100 * max(vr):.1f}% across arm x metric pairs; the largest "
                   f"shift in a point estimate was {shift:.2f} unadjusted standard errors (randomization "
                   "balanced the covariate, so adjustment changes precision, not the estimand).")
    inter = segments.get("interactions", [])
    if inter:
        sig = [i for i in inter if i["p_value"] < a.alpha]
        out.append(f"Segment heterogeneity: {len(sig)} of {len(inter)} interaction tests have p < {a.alpha} "
                   "(exploratory, unadjusted across this family).")
    return out
