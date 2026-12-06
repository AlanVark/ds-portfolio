"""Typed run configuration. Invalid configuration fails before any data is read."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(_Strict):
    unit: str = "station_id"
    time: str = "week"
    treatment: str = "treatment_start"
    outcome: str = "cost_per_unit"
    covariates: list[str] = Field(default_factory=list)
    segment: str | None = None
    forbidden_columns: list[str] = Field(default_factory=lambda: ["true_effect"])

    @model_validator(mode="after")
    def _no_leaky_covariates(self) -> DataConfig:
        reserved = {self.unit, self.time, self.treatment, self.outcome, *self.forbidden_columns}
        bad = sorted(set(self.covariates) & reserved)
        if bad:
            raise ValueError(f"covariates may not include outcome/treatment/forbidden columns: {bad}")
        return self


class EstimationConfig(_Strict):
    control_group: Literal["never_treated", "not_yet_treated"] = "never_treated"
    n_boot: int = Field(499, ge=49, le=20000)
    seed: int = 2026
    alpha: float = Field(0.05, gt=0, lt=0.5)
    event_window: tuple[int, int] = (-12, 16)
    min_controls_per_cell: int = Field(5, ge=1)
    placebo_shift: int = Field(6, ge=1)

    @model_validator(mode="after")
    def _window(self) -> EstimationConfig:
        lo, hi = self.event_window
        if not (lo < -1 < 0 <= hi):
            raise ValueError("event_window must satisfy lo < -1 and hi >= 0")
        return self


class DecisionConfig(_Strict):
    direction: Literal["lower_is_better", "higher_is_better"] = "lower_is_better"
    min_practical_effect: float = Field(0.02, ge=0)
    warn_abs_smd: float = Field(0.25, gt=0)  # level imbalance is absorbed by unit FE; warn only
    pretrend_p_min: float = Field(0.10, gt=0, lt=1)


class SimulationConfig(_Strict):
    n_stations: int = Field(120, ge=10)
    n_weeks: int = Field(78, ge=10)
    cohorts: list[int] = Field(default_factory=lambda: [30, 42, 54])
    cohort_share: list[float] = Field(default_factory=lambda: [0.2, 0.2, 0.2])
    base_effect: float = -0.06
    dynamic_slope: float = -0.01
    dynamic_cap: int = 8
    large_station_multiplier: float = 1.5
    scenario: Literal["parallel", "null", "violated_trend"] = "parallel"
    trend_violation: float = 0.004
    noise_sd: float = Field(0.05, ge=0)
    missing_rate: float = Field(0.0, ge=0, lt=0.5)
    dirty_records: int = Field(0, ge=0, le=500)  # per cleaning rule; exercises cleaning.py
    seed: int = 7

    @model_validator(mode="after")
    def _cohorts(self) -> SimulationConfig:
        if len(self.cohorts) != len(self.cohort_share):
            raise ValueError("cohorts and cohort_share must have equal length")
        if sum(self.cohort_share) >= 1:
            raise ValueError("cohort_share must sum to < 1 so never-treated stations exist")
        if any(g < 2 or g > self.n_weeks for g in self.cohorts):
            raise ValueError("every cohort start must be within [2, n_weeks]")
        return self


class CleaningConfig(_Strict):
    """Rules applied to the raw panel before the data contract. Every rule is counted in the log."""

    enabled: bool = True
    min_week: int = 1
    max_week: int = Field(520, ge=2)
    max_hours_per_unit: float = Field(0.10, gt=0)  # 6 labour-minutes per unit is physically implausible
    hours_mad_z: float = Field(8.0, gt=2)          # robust z of log(hours/unit) within station

    @model_validator(mode="after")
    def _range(self) -> CleaningConfig:
        if self.min_week >= self.max_week:
            raise ValueError("min_week must be < max_week")
        return self


class CrossSectionConfig(_Strict):
    """Station-level (one row per station) estimators: naive, regression, IPW, AIPW."""

    enabled: bool = True
    post_start: int | None = None       # None = last adoption week, so every adopter is treated
    include_pre_outcome: bool = True    # lagged outcome as a covariate
    log_covariates: bool = True         # log1p of non-negative covariates
    trim: tuple[float, float] = (0.05, 0.95)
    ridge: float = Field(1e-6, ge=0)

    @model_validator(mode="after")
    def _trim(self) -> CrossSectionConfig:
        lo, hi = self.trim
        if not (0 <= lo < 0.5 < hi <= 1):
            raise ValueError("trim must satisfy 0 <= low < 0.5 < high <= 1")
        return self


class SensitivityConfig(_Strict):
    confounder_effects: list[float] = Field(default_factory=lambda: [0.02, 0.05, 0.10])
    confounder_imbalances: list[float] = Field(default_factory=lambda: [0.1, 0.3, 0.5])


class HillstromConfig(_Strict):
    """Real-data validation on the randomized Hillstrom e-mail experiment."""

    path: str = "data/raw/hillstrom.csv"
    outcomes: list[str] = Field(default_factory=lambda: ["visit", "conversion", "spend"])
    selection_strength: float = Field(1.0, ge=0, le=5)
    selection_seed: int = 20080320
    n_boot: int = Field(200, ge=19, le=5000)
    trim: tuple[float, float] = (0.01, 0.99)

    @model_validator(mode="after")
    def _outcomes(self) -> HillstromConfig:
        bad = sorted(set(self.outcomes) - {"visit", "conversion", "spend"})
        if bad:
            raise ValueError(f"unknown Hillstrom outcomes: {bad}")
        return self


class Config(_Strict):
    data: DataConfig = Field(default_factory=DataConfig)
    estimation: EstimationConfig = Field(default_factory=EstimationConfig)
    decision: DecisionConfig = Field(default_factory=DecisionConfig)
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)
    cross_section: CrossSectionConfig = Field(default_factory=CrossSectionConfig)
    sensitivity: SensitivityConfig = Field(default_factory=SensitivityConfig)
    hillstrom: HillstromConfig = Field(default_factory=HillstromConfig)

    @model_validator(mode="after")
    def _sim_inside_cleaning_range(self) -> Config:
        if self.simulation.n_weeks > self.cleaning.max_week:
            raise ValueError("simulation.n_weeks exceeds cleaning.max_week; simulated weeks would be dropped")
        return self


def load_config(path: str | Path) -> Config:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Config.model_validate(raw)
