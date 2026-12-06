"""Test selector: map a typed experiment design to the analysis it supports, and refuse invalid ones.

The selector is deliberately conservative: when the planned analysis would give miscalibrated p-values
(unit of analysis finer than the unit of randomization without cluster-robust inference, a paired
test on unpaired data, fixed-horizon tests under continuous monitoring) it refuses; when the analysis is
valid but sub-optimal or fragile (pooled-variance t, tiny expected cells, heavy tails, many arms) it
recommends an alternative and warns.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .config import ExperimentConfig, MetricSpec

# test -> metric types it handles, whether it is a paired test, whether it is valid under clustering
TEST_SPECS: dict[str, dict] = {
    "welch_t": {"types": {"continuous", "ordinal", "binary", "count"}, "paired": False, "cluster_ok": False},
    "student_t": {"types": {"continuous", "ordinal"}, "paired": False, "cluster_ok": False},
    "paired_t": {"types": {"continuous", "ordinal"}, "paired": True, "cluster_ok": False},
    "two_proportion_z": {"types": {"binary"}, "paired": False, "cluster_ok": False},
    "fisher_exact": {"types": {"binary"}, "paired": False, "cluster_ok": False},
    "chi2_independence": {"types": {"binary", "ordinal"}, "paired": False, "cluster_ok": False},
    "mcnemar": {"types": {"binary"}, "paired": True, "cluster_ok": False},
    "mann_whitney_u": {"types": {"ordinal", "continuous"}, "paired": False, "cluster_ok": False},
    "permutation": {"types": {"continuous", "binary", "ordinal", "count"}, "paired": False,
                    "cluster_ok": False},
    "ols_hc1": {"types": {"continuous", "binary", "count"}, "paired": False, "cluster_ok": False},
    "ols_cr1": {"types": {"continuous", "binary", "count", "ordinal"}, "paired": False, "cluster_ok": True},
    "cluster_means_welch": {"types": {"continuous", "binary", "count", "ordinal"}, "paired": False,
                            "cluster_ok": True},
    "poisson_rate": {"types": {"count"}, "paired": False, "cluster_ok": False},
    "delta_ratio": {"types": {"ratio"}, "paired": False, "cluster_ok": True},
}


@dataclass
class Recommendation:
    """Selector output. ``status`` is ok, warn or refuse; ``test`` is what should be run."""

    metric: str
    status: str
    test: str | None
    planned: str
    rationale: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    refusals: list = field(default_factory=list)
    robustness_checks: list = field(default_factory=list)

    def as_dict(self) -> dict:
        """Plain dict for JSON/markdown."""
        return asdict(self)


def _sel_default_test(metric: MetricSpec, exp: ExperimentConfig, profile: dict, rec: Recommendation) -> str:
    if exp.paired_design:
        if metric.type == "binary":
            rec.rationale.append("paired binary outcomes -> McNemar on discordant pairs")
            return "mcnemar"
        if metric.type == "ordinal":
            rec.warnings.append("signed-rank test not implemented: paired t on scores treats the ordinal "
                                "scale as interval; confirm with a sign-flip randomization test")
        rec.rationale.append("paired / pre-post design -> paired t on within-unit differences")
        return "paired_t"
    if exp.clustered:
        if metric.type == "ratio":
            rec.rationale.append("ratio metric computed per randomization unit -> delta method")
            return "delta_ratio"
        rec.rationale.append(f"randomized by {exp.randomization_unit}, analysed per {exp.analysis_unit} -> "
                             "OLS with cluster-robust (CR1) SEs, clusters = randomization units")
        return "ols_cr1"
    if metric.type == "binary":
        n = profile.get("n_per_arm")
        p = metric.baseline_rate
        min_cell = profile.get("min_expected_cell")
        if min_cell is None and n is not None and p is not None:
            min_cell = n * min(p, 1 - p)
        if min_cell is not None and min_cell < 5:
            rec.rationale.append(f"binary outcome with smallest expected cell {min_cell:.1f} < 5 -> "
                                 "Fisher exact test")
            return "fisher_exact"
        rec.rationale.append("binary outcome, adequate expected cells -> two-proportion z-test")
        return "two_proportion_z"
    if metric.type == "ordinal":
        rec.rationale.append("ordinal outcome -> Mann-Whitney U (estimand: probability of superiority)")
        return "mann_whitney_u"
    if metric.type == "count":
        rec.rationale.append("count outcome per unit exposure -> Poisson rate comparison with an "
                             "overdispersion check (quasi-Poisson if phi > 1.5)")
        return "poisson_rate"
    if metric.type == "ratio":
        rec.rationale.append("ratio of sums whose denominator varies by unit -> delta method")
        return "delta_ratio"
    rec.rationale.append("continuous outcome -> Welch t (no equal-variance assumption)")
    return "welch_t"


def select_test(exp: ExperimentConfig, metric: MetricSpec | None = None, profile: dict | None = None
                ) -> Recommendation:
    """Recommend (or refuse) the analysis for one metric of an experiment.

    ``profile`` may carry observed facts: n_per_arm, min_expected_cell, n_clusters, variance_ratio,
    pairs_matched (bool), heavy_tailed (bool).
    """
    metric = metric or exp.primary_metric
    profile = profile or {}
    planned = exp.planned_analysis
    rec = Recommendation(metric=metric.name, status="ok", test=None, planned=planned)

    if exp.stopping_rule.type == "continuous_monitoring":
        rec.refusals.append("continuous monitoring with fixed-horizon tests inflates Type I error well "
                            "above alpha (measured in the peeking validation); use stopping_rule "
                            "group_sequential with alpha spending, or analyse once at the planned horizon")
    elif exp.stopping_rule.type == "group_sequential":
        rec.rationale.append(f"{exp.stopping_rule.looks} interim looks with {exp.stopping_rule.spending} "
                             "alpha spending; compare each look's z to its boundary, not to 1.96")

    default = _sel_default_test(metric, exp, profile, rec)
    test = default
    if planned != "auto":
        spec = TEST_SPECS[planned]
        if exp.clustered and not spec["cluster_ok"]:
            rec.refusals.append(
                f"randomized by {exp.randomization_unit} but analysed per {exp.analysis_unit} with "
                f"{planned}, which treats {exp.analysis_unit}s as independent: SEs are too small and the "
                f"Type I error is inflated; use {default} (cluster-robust) or analyse cluster means")
        elif spec["paired"] and not exp.paired_design:
            rec.refusals.append(f"{planned} is a paired test but the design is not paired (independent "
                                f"samples); use {default}")
        elif profile.get("pairs_matched") is False and spec["paired"]:
            rec.refusals.append("paired test requested but pair ids do not match one-to-one")
        elif metric.type not in spec["types"]:
            rec.refusals.append(f"{planned} does not handle a {metric.type} outcome; use {default}")
        else:
            test = planned
            if exp.paired_design and not spec["paired"]:
                rec.warnings.append(f"{planned} ignores the pairing: observations are not independent; "
                                    f"{default} is the valid analysis")
                test = default
            if planned == "student_t":
                vr = profile.get("variance_ratio")
                unbalanced = max(exp.allocation) / min(exp.allocation) > 1.25
                if unbalanced or (vr is not None and vr > 2):
                    rec.warnings.append("pooled-variance Student t is miscalibrated with unequal variances "
                                        "and unequal arms; Welch t recommended")
                    test = "welch_t"
            if planned == "two_proportion_z" and default == "fisher_exact":
                rec.warnings.append("expected cell counts < 5: z approximation unreliable; Fisher exact "
                                    "recommended")
                test = "fisher_exact"
            if planned == "mann_whitney_u" and exp.estimand == "ate_absolute":
                rec.warnings.append("Mann-Whitney tests stochastic ordering, not the mean difference named "
                                    "in the estimand; use welch_t for a mean effect")
            if planned in ("chi2_independence",) and default == "fisher_exact":
                rec.warnings.append("expected counts < 5: chi-square approximation unreliable; Fisher exact")
                test = "fisher_exact"

    if exp.clustered:
        g = profile.get("n_clusters") or exp.expected_n_clusters
        if g is not None and g < 30:
            rec.warnings.append(f"only {g} clusters: cluster-robust t(G-1) inference can over-reject; "
                                "consider a cluster-level randomization test")
        if exp.icc is None:
            rec.warnings.append("no ICC supplied: the design effect (and so the required sample) is unknown")
    if metric.heavy_tailed or profile.get("heavy_tailed"):
        rec.warnings.append("heavy-tailed outcome: report the Welch mean effect with bootstrap and "
                            "capped-mean sensitivity checks; a few large values can dominate")
        rec.robustness_checks += ["bootstrap_mean_diff", "capped_mean_welch", "yuen_trimmed"]
    if exp.pre_period_covariate and test in ("welch_t", "two_proportion_z", "ols_hc1"):
        rec.robustness_checks.append(f"cuped({exp.pre_period_covariate})")
    n_comp = (len(exp.arms) - 1) * (1 + len(exp.secondary_metrics))
    if n_comp > 1:
        rec.rationale.append(f"{n_comp} arm x metric comparisons in the confirmatory family -> "
                             f"{exp.multiple_testing} adjustment")

    rec.test = None if rec.refusals else test
    rec.status = "refuse" if rec.refusals else ("warn" if rec.warnings else "ok")
    return rec


def select_all(exp: ExperimentConfig, profiles: dict | None = None) -> list[Recommendation]:
    """Recommendations for primary, secondary and guardrail metrics."""
    profiles = profiles or {}
    metrics = [exp.primary_metric, *exp.secondary_metrics, *exp.guardrails]
    return [select_test(exp, m, profiles.get(m.name)) for m in metrics]
