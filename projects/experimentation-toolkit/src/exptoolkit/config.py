"""Typed configuration. An invalid experiment or analysis config fails before any data is read."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

MetricType = Literal["continuous", "binary", "ordinal", "count", "ratio"]
TestName = Literal[
    "auto", "welch_t", "student_t", "paired_t", "two_proportion_z", "fisher_exact", "chi2_independence",
    "mcnemar", "mann_whitney_u", "permutation", "ols_hc1", "ols_cr1", "cluster_means_welch",
    "poisson_rate", "delta_ratio",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MetricSpec(_Strict):
    """A metric with the baseline numbers needed for planning."""

    name: str
    type: MetricType
    baseline_mean: float | None = None      # continuous / count / ratio
    baseline_sd: float | None = Field(None, gt=0)
    baseline_rate: float | None = Field(None, gt=0, lt=1)  # binary
    heavy_tailed: bool = False
    numerator: str | None = None             # ratio metrics: per-randomization-unit columns
    denominator: str | None = None
    direction: Literal["increase", "decrease", "either"] = "either"
    guardrail_tolerance: float | None = None  # max acceptable degradation (absolute), guardrails only

    @model_validator(mode="after")
    def _baselines(self) -> MetricSpec:
        if self.type == "ratio" and not (self.numerator and self.denominator):
            raise ValueError(f"ratio metric '{self.name}' needs numerator and denominator columns")
        return self


class StoppingRule(_Strict):
    type: Literal["fixed_horizon", "group_sequential", "continuous_monitoring"] = "fixed_horizon"
    looks: int = Field(1, ge=1, le=50)
    spending: Literal["obf", "pocock"] = "obf"

    @model_validator(mode="after")
    def _looks(self) -> StoppingRule:
        if self.type == "fixed_horizon" and self.looks != 1:
            raise ValueError("fixed_horizon allows exactly one (final) look")
        if self.type == "group_sequential" and self.looks < 2:
            raise ValueError("group_sequential needs looks >= 2")
        return self


class ExperimentConfig(_Strict):
    """Preregistration-level description of an experiment (what the test selector reasons about)."""

    name: str
    hypothesis: str
    randomization_unit: str
    analysis_unit: str
    arms: list[str] = Field(min_length=2)
    control_arm: str
    allocation: list[float]
    estimand: Literal["ate_absolute", "ate_relative", "rate_ratio", "ratio_metric_difference",
                      "probability_of_superiority", "paired_mean_difference"] = "ate_absolute"
    primary_metric: MetricSpec
    secondary_metrics: list[MetricSpec] = Field(default_factory=list)
    guardrails: list[MetricSpec] = Field(default_factory=list)
    planned_analysis: TestName = "auto"
    paired_design: bool = False
    pre_period_covariate: str | None = None
    stopping_rule: StoppingRule = Field(default_factory=StoppingRule)
    eligibility: str
    alpha: float = Field(0.05, gt=0, lt=0.5)
    power: float = Field(0.8, gt=0.5, lt=1)
    mde: float = Field(gt=0)                     # absolute, on the primary metric's scale
    multiple_testing: Literal["holm", "bonferroni", "bh"] = "holm"
    daily_eligible_units: int = Field(gt=0)
    min_runtime_days: int = Field(7, ge=1)
    max_runtime_days: int = Field(56, ge=1)
    expected_cluster_size: float | None = Field(None, ge=1)
    icc: float | None = Field(None, ge=0, lt=1)
    expected_n_clusters: int | None = Field(None, ge=2)

    @model_validator(mode="after")
    def _arms(self) -> ExperimentConfig:
        if self.control_arm not in self.arms:
            raise ValueError("control_arm must be one of arms")
        if len(set(self.arms)) != len(self.arms):
            raise ValueError("arm names must be unique")
        if len(self.allocation) != len(self.arms) or any(a <= 0 for a in self.allocation):
            raise ValueError("allocation needs one positive share per arm")
        if abs(sum(self.allocation) - 1) > 1e-6:
            raise ValueError("allocation shares must sum to 1")
        names = [m.name for m in [self.primary_metric, *self.secondary_metrics, *self.guardrails]]
        if len(set(names)) != len(names):
            raise ValueError("metric names must be unique across primary, secondary and guardrails")
        if self.min_runtime_days > self.max_runtime_days:
            raise ValueError("min_runtime_days must be <= max_runtime_days")
        pm = self.primary_metric
        if pm.type == "binary" and pm.baseline_rate is None:
            raise ValueError("binary primary metric needs baseline_rate for planning")
        if pm.type in ("continuous", "ordinal") and pm.baseline_sd is None:
            raise ValueError(f"{pm.type} primary metric needs baseline_sd for planning")
        if pm.type == "count" and pm.baseline_mean is None:
            raise ValueError("count primary metric needs baseline_mean (events per unit)")
        if pm.type == "ratio" and pm.baseline_sd is None:
            raise ValueError("ratio primary metric needs baseline_sd (per-unit linearized SD) for planning")
        return self

    @property
    def clustered(self) -> bool:
        """Analysis units nested in coarser randomization units (e.g. randomize stores, analyse orders)."""
        return self.randomization_unit != self.analysis_unit


class MetricColumn(_Strict):
    name: str
    type: Literal["continuous", "binary"]
    heavy_tailed: bool = False


class AnalysisConfig(_Strict):
    """How to read and analyse a finished experiment's unit-level data."""

    arm_column: str = "segment"
    control_arm: str = "No E-Mail"
    treatment_arms: list[str] = Field(default_factory=lambda: ["Mens E-Mail", "Womens E-Mail"])
    expected_shares: list[float] = Field(default_factory=lambda: [1 / 3, 1 / 3, 1 / 3])
    metrics: list[MetricColumn] = Field(default_factory=lambda: [
        MetricColumn(name="visit", type="binary"), MetricColumn(name="conversion", type="binary"),
        MetricColumn(name="spend", type="continuous", heavy_tailed=True)])
    pre_covariate: str | None = "history"
    pre_covariate_is_pre_treatment: bool = True
    segment_column: str | None = "purchase_history"
    segment_metrics: list[str] = Field(default_factory=lambda: ["visit", "conversion"])
    multiple_testing: Literal["holm", "bonferroni", "bh"] = "holm"
    alpha: float = Field(0.05, gt=0, lt=0.5)
    srm_p_threshold: float = Field(0.001, gt=0, lt=0.1)
    n_boot: int = Field(2000, ge=199, le=50000)
    trim: float = Field(0.1, gt=0, lt=0.5)
    cap_quantile: float = Field(0.99, gt=0.5, lt=1)
    seed: int = 2026
    min_rows: int = Field(100, ge=10)

    @model_validator(mode="after")
    def _arms(self) -> AnalysisConfig:
        arms = [self.control_arm, *self.treatment_arms]
        if len(set(arms)) != len(arms) or not self.treatment_arms:
            raise ValueError("control and treatment arms must be distinct and non-empty")
        if len(self.expected_shares) != len(arms) or abs(sum(self.expected_shares) - 1) > 1e-6:
            raise ValueError("expected_shares must give one share per arm (control first) summing to 1")
        names = [m.name for m in self.metrics]
        if len(set(names)) != len(names):
            raise ValueError("metric names must be unique")
        bad = set(self.segment_metrics) - set(names)
        if bad:
            raise ValueError(f"segment_metrics not among metrics: {sorted(bad)}")
        if self.pre_covariate and self.pre_covariate in names:
            raise ValueError("pre_covariate cannot be an outcome metric (it would be post-treatment)")
        if self.pre_covariate and not self.pre_covariate_is_pre_treatment:
            raise ValueError("CUPED/regression adjustment needs a covariate measured before randomization")
        return self


class ValidationConfig(_Strict):
    """Monte Carlo validation suite settings (all seeds fixed and stored with the results)."""

    seed: int = 20261205
    reps: int = Field(2000, ge=50)
    n_per_arm: int = Field(200, ge=10)
    power_reps: int = Field(1000, ge=50)
    effect_size_d: float = Field(0.25, gt=0)
    cluster_count: int = Field(40, ge=4)
    cluster_size: int = Field(25, ge=2)
    icc: float = Field(0.05, ge=0, lt=1)
    cuped_rho: float = Field(0.7, gt=-1, lt=1)
    peeking_reps: int = Field(10000, ge=100)
    peeking_looks: list[int] = Field(default_factory=lambda: [1, 2, 5, 10, 20])
    n_per_look: int = Field(50, ge=5)
    permutation_reps: int = Field(300, ge=20)
    alpha: float = Field(0.05, gt=0, lt=0.5)


class Config(_Strict):
    experiment: ExperimentConfig
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)


def load_config(path: str | Path) -> Config:
    """Read and validate a YAML config."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Config.model_validate(raw)
