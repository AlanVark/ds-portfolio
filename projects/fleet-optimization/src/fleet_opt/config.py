"""Typed run configuration. Invalid configuration fails before any data is read."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelConfig(_Strict):
    """Operating rules that turn the input tables into MILP parameters."""

    shift_hours: float = Field(10.0, gt=0, le=24)
    charger_window_hours: float = Field(10.0, gt=0, le=24)
    driver_pool: int | None = Field(40, ge=1)
    penalty_per_unit: float = Field(12.0, ge=0)
    demand_mode: Literal["penalty", "hard"] = "penalty"
    min_vehicles_per_zone: int = Field(1, ge=0)


class ScenarioConfig(_Strict):
    n_in_sample: int = Field(500, ge=1, le=5000)          # Benders SAA scenarios (Latin hypercube)
    n_extensive: int = Field(8, ge=1, le=40)              # extensive-form MILP cross-check scenarios
    n_out_of_sample: int = Field(20000, ge=50, le=500000)  # held-out Monte Carlo test scenarios
    correlation: float = Field(0.5, ge=0, le=1)
    seed: int = 2026
    breakdown_probs: list[float] = Field(default_factory=lambda: [0.05, 0.10])
    charger_downtime_prob: float = Field(0.25, ge=0, le=1)
    stress_demand_multiplier: float = Field(1.2, gt=0)

    @model_validator(mode="after")
    def _probs(self) -> ScenarioConfig:
        if any(p < 0 or p >= 1 for p in self.breakdown_probs):
            raise ValueError("breakdown_probs must lie in [0, 1)")
        return self


class SolverConfig(_Strict):
    time_limit_s: float = Field(20.0, gt=0)
    node_limit: int = Field(5000, ge=1)
    mip_gap: float = Field(1e-4, ge=0, lt=0.5)
    pivot_rule: Literal["dantzig", "bland"] = "dantzig"
    max_lp_iterations: int = Field(20000, ge=10)
    seed_with_greedy: bool = True


class RoutingConfig(_Strict):
    instances: list[str] = Field(default_factory=lambda: [
        "solomon25_C101", "solomon25_R101", "solomon25_RC101", "solomon100_C101", "solomon100_R101"])
    distance_convention: Literal["double", "trunc1"] = "double"
    time_limit_s: float = Field(120.0, gt=0)      # safety cap per instance; iteration limits drive results
    rr_iterations: int = Field(400, ge=0)          # ruin-and-recreate iterations (deterministic given seed)
    seed: int = 7
    lambdas: list[float] = Field(default_factory=lambda: [1.0, 2.0])
    alpha1s: list[float] = Field(default_factory=lambda: [1.0, 0.5, 0.0])
    n_local_search_starts: int = Field(3, ge=1)

    @model_validator(mode="after")
    def _grid(self) -> RoutingConfig:
        if any(a < 0 or a > 1 for a in self.alpha1s):
            raise ValueError("alpha1s must lie in [0, 1] (alpha2 = 1 - alpha1)")
        return self


class AnalysisConfig(_Strict):
    penalty_grid: list[float] = Field(default_factory=lambda: [3.0, 6.0, 12.0, 25.0, 50.0])
    ev_fixed_cost_multipliers: list[float] = Field(default_factory=lambda: [0.7, 0.85, 1.0, 1.15, 1.3])
    demand_multipliers: list[float] = Field(default_factory=lambda: [1.0, 1.2])
    sensitivity_time_limit_s: float = Field(30.0, gt=0)


class DecisionConfig(_Strict):
    target_service_level: float = Field(0.98, gt=0, le=1)
    max_gap_for_recommendation: float = Field(0.02, ge=0, lt=1)
    max_utilization_warn: float = Field(0.95, gt=0, le=1)


class Config(_Strict):
    model: ModelConfig = Field(default_factory=ModelConfig)
    scenarios: ScenarioConfig = Field(default_factory=ScenarioConfig)
    solver: SolverConfig = Field(default_factory=SolverConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    decision: DecisionConfig = Field(default_factory=DecisionConfig)

    @model_validator(mode="after")
    def _cross(self) -> Config:
        if self.decision.max_gap_for_recommendation < self.solver.mip_gap:
            raise ValueError("decision.max_gap_for_recommendation must be >= solver.mip_gap")
        return self


def load_config(path: str | Path) -> Config:
    """Read and validate a YAML config; unknown keys raise."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Config.model_validate(raw)
