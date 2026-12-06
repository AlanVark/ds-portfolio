"""Typed run configuration. Invalid configuration fails before any data is read."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(_Strict):
    """Where the M5-format snapshot lives and which part of it to use."""

    sales_file: str = "sales_train_evaluation.csv"
    calendar_file: str = "calendar.csv"
    prices_file: str = "sell_prices.csv"
    stores: list[str] | None = None  # subset of store_id values; None = all
    max_items_per_store: int | None = Field(None, ge=1)
    as_of: str | None = None  # ISO date the snapshot is judged against for freshness; None = last sales day


class UnexpectedPeakConfig(_Strict):
    store: str = "TX_1"
    days_before_end: int = Field(105, ge=1)
    length: int = Field(4, ge=1, le=14)
    multiplier: float = Field(2.5, gt=1)


class ColdStartConfig(_Strict):
    store: str = "WI_2"
    launch_days_before_end: int = Field(49, ge=7)
    ramp_days: int = Field(21, ge=0)


class SimulationConfig(_Strict):
    """Synthetic generator in the M5 file schema with planted, known data issues."""

    start_date: str = "2013-01-01"
    n_days: int = Field(1100, ge=200)
    future_days: int = Field(28, ge=0)  # calendar + price rows beyond the last sales day, as in M5
    stores: list[str] = Field(default_factory=lambda: ["CA_1", "CA_2", "TX_1", "TX_2", "WI_1"])
    departments: dict[str, list[str]] = Field(default_factory=lambda: {
        "FOODS": ["FOODS_1", "FOODS_2"], "HOBBIES": ["HOBBIES_1"], "HOUSEHOLD": ["HOUSEHOLD_1"]})
    items_per_dept: int = Field(8, ge=1)
    intermittent_share: float = Field(0.3, ge=0, le=1)
    launch_share: float = Field(0.1, ge=0, le=0.5)
    discontinue_share: float = Field(0.05, ge=0, le=0.5)
    promo_rate: float = Field(0.04, ge=0, le=0.5)
    promo_discount: float = Field(0.25, gt=0, lt=0.9)
    elasticity: float = Field(1.5, ge=0)
    trend_per_year: float = 0.05
    weekly_amplitude: float = Field(1.0, ge=0, le=2)
    yearly_amplitude: float = Field(0.15, ge=0, lt=1)
    holiday_lift: float = Field(0.6, ge=0)
    dispersion: float = Field(5.0, gt=0)  # gamma-Poisson shape; smaller = noisier
    unexpected_peak: UnexpectedPeakConfig | None = Field(default_factory=UnexpectedPeakConfig)
    cold_start: ColdStartConfig | None = Field(default_factory=ColdStartConfig)
    inject_issues: bool = True
    n_duplicate_rows: int = Field(3, ge=0)
    n_negative_cells: int = Field(20, ge=0)
    n_missing_cells: int = Field(40, ge=0)
    n_gap_days: int = Field(2, ge=0)
    n_price_gaps: int = Field(10, ge=0)
    n_stockouts: int = Field(4, ge=0)
    n_gross_errors: int = Field(2, ge=0)
    seed: int = 11

    @field_validator("stores")
    @classmethod
    def _store_names(cls, v: list[str]) -> list[str]:
        if not v or len(set(v)) != len(v) or any("_" not in s for s in v):
            raise ValueError("stores must be unique STATE_n names, e.g. CA_1")
        return v

    @model_validator(mode="after")
    def _planted(self) -> SimulationConfig:
        if self.unexpected_peak and self.unexpected_peak.store not in self.stores:
            raise ValueError("unexpected_peak.store must be one of stores")
        if self.unexpected_peak and self.unexpected_peak.days_before_end >= self.n_days - 60:
            raise ValueError("unexpected_peak must leave at least 60 days of history before it")
        if self.cold_start:
            if self.cold_start.store in self.stores:
                raise ValueError("cold_start.store must be a new store, not one of stores")
            if self.cold_start.launch_days_before_end >= self.n_days - 60:
                raise ValueError("cold_start launch must be after at least 60 days of history")
        return self


class CleaningConfig(_Strict):
    impute_weeks: int = Field(4, ge=1, le=12)  # same-weekday weeks used to impute missing cells
    stockout_min_run: int = Field(7, ge=3)  # consecutive zeros (causal) before a stockout flag
    stockout_min_rate: float = Field(2.0, gt=0)  # trailing 28-day mean units/day required
    item_outlier_k: float = Field(10.0, gt=0)  # gross-error rule at item level
    node_outlier_k: float = Field(4.0, gt=0)  # unexplained-surge rule at bottom node level
    outlier_window: int = Field(28, ge=7)
    promo_threshold: float = Field(0.9, gt=0, lt=1)  # price / regular price below this = promotion


class BacktestConfig(_Strict):
    horizon: int = Field(28, ge=1, le=56)
    n_origins: int = Field(8, ge=2)
    step: int = Field(28, ge=1)
    min_calib_origins: int = Field(3, ge=1)
    min_history_days: int = Field(56, ge=14)  # below this a node is cold-start -> hierarchy-share fallback

    @model_validator(mode="after")
    def _calib(self) -> BacktestConfig:
        if self.min_calib_origins >= self.n_origins:
            raise ValueError("min_calib_origins must be < n_origins so some origins are evaluated")
        return self


class EtsConfig(_Strict):
    fit_window: int = Field(365, ge=28)
    max_iter: int = Field(250, ge=20)


class DynRegConfig(_Strict):
    fit_window: int = Field(730, ge=56)
    weekly_k: int = Field(3, ge=1, le=3)
    yearly_k: int = Field(4, ge=0, le=10)
    ar_order: int = Field(7, ge=0, le=28)
    ridge: float = Field(1e-2, ge=0)


class GbmConfig(_Strict):
    n_trees: int = Field(200, ge=1)
    max_depth: int = Field(4, ge=1, le=8)
    learning_rate: float = Field(0.08, gt=0, le=1)
    min_leaf: int = Field(30, ge=1)
    l2: float = Field(1.0, ge=0)
    n_bins: int = Field(32, ge=4, le=255)
    subsample: float = Field(0.8, gt=0, le=1)
    train_window: int = Field(365, ge=28)
    lags: list[int] = Field(default_factory=lambda: [28, 35, 42, 49])
    seed: int = 5


class ModelsConfig(_Strict):
    candidates: list[Literal["ets", "dynreg", "gbm"]] = Field(
        default_factory=lambda: ["ets", "dynreg", "gbm"], min_length=1)
    season: int = Field(7, ge=2)
    ets: EtsConfig = Field(default_factory=EtsConfig)
    dynreg: DynRegConfig = Field(default_factory=DynRegConfig)
    gbm: GbmConfig = Field(default_factory=GbmConfig)


class HierarchyConfig(_Strict):
    reconciliation: Literal["none", "bottom_up", "ols", "wls_struct", "mint_shrink"] = "mint_shrink"


class ProbabilisticConfig(_Strict):
    quantiles: list[float] = Field(default_factory=lambda: [0.1, 0.5, 0.8, 0.9])
    bucket_days: int = Field(7, ge=1)

    @field_validator("quantiles")
    @classmethod
    def _q(cls, v: list[float]) -> list[float]:
        if not v or any(not 0 < q < 1 for q in v) or 0.5 not in v:
            raise ValueError("quantiles must lie in (0, 1) and include 0.5")
        return sorted(set(v))


class GateConfig(_Strict):
    level: Literal["total", "state", "store", "store_cat"] = "store"
    min_improvement: float = Field(0.02, ge=0, lt=1)


class CapacityConfig(_Strict):
    cost_under_per_hour: float = Field(75.0, gt=0)  # cost of one labour-hour short (overtime/agency/backlog)
    cost_over_per_hour: float = Field(25.0, gt=0)  # cost of one idle scheduled labour-hour
    units_per_hour: float = Field(10.0, gt=0)
    shift_hours: float = Field(8.0, gt=0)
    tau_grid: list[float] = Field(default_factory=lambda: [round(0.5 + 0.05 * i, 2) for i in range(10)])
    n_boot: int = Field(999, ge=99)
    seed: int = 3

    @property
    def critical_ratio(self) -> float:
        return self.cost_under_per_hour / (self.cost_under_per_hour + self.cost_over_per_hour)

    @field_validator("tau_grid")
    @classmethod
    def _grid(cls, v: list[float]) -> list[float]:
        if len(v) < 2 or any(not 0 < t < 1 for t in v):
            raise ValueError("tau_grid needs at least two levels in (0, 1)")
        return sorted(set(v))


class MonitoringConfig(_Strict):
    max_staleness_days: int = Field(2, ge=0)
    psi_warn: float = Field(0.10, gt=0)
    psi_alert: float = Field(0.25, gt=0)
    psi_bins: int = Field(10, ge=3)
    reference_days: int = Field(364, ge=28)
    current_days: int = Field(28, ge=7)
    max_alerts: int = Field(5, ge=1)

    @model_validator(mode="after")
    def _psi(self) -> MonitoringConfig:
        if self.psi_alert <= self.psi_warn:
            raise ValueError("psi_alert must exceed psi_warn")
        return self


class Config(_Strict):
    data: DataConfig = Field(default_factory=DataConfig)
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    hierarchy: HierarchyConfig = Field(default_factory=HierarchyConfig)
    probabilistic: ProbabilisticConfig = Field(default_factory=ProbabilisticConfig)
    gate: GateConfig = Field(default_factory=GateConfig)
    capacity: CapacityConfig = Field(default_factory=CapacityConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)

    @model_validator(mode="after")
    def _no_future_lags(self) -> Config:
        # Direct multi-horizon strategy: every lag must be >= the longest horizon, otherwise a
        # forecast for origin + h would need sales after the origin (look-ahead leakage).
        short = [lag for lag in self.models.gbm.lags if lag < self.backtest.horizon]
        if short:
            raise ValueError(f"gbm lags {short} are shorter than horizon {self.backtest.horizon}: leakage")
        if self.models.season > self.backtest.min_history_days:
            raise ValueError("season length must not exceed min_history_days")
        return self


def load_config(path: str | Path) -> Config:
    """Read a YAML file into a validated, frozen Config."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Config.model_validate(raw)
