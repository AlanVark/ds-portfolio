"""Typed run configuration. Invalid configuration fails before any data is read."""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

BUCKETS = ("labor", "fuel", "fleet", "other")
ROUTE_TYPES = ("urban", "suburban", "rural", "same_day")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(_Strict):
    snapshot_ts: datetime | None = None          # as-of cutoff on loaded_at (UTC); None = everything loaded
    early_snapshot_ts: datetime | None = None    # optional earlier cutoff, to show what late data changes
    base_period: tuple[date, date] = (date(2026, 9, 13), date(2026, 10, 10))
    comparison_period: tuple[date, date] = (date(2026, 10, 11), date(2026, 11, 7))
    min_site_coverage: float = Field(0.95, gt=0, le=1)   # share of expected site-days present, per period
    metrics_file: str = "configs/metrics.yml"     # relative paths resolve next to the config file
    metric: str = "cost_per_package"
    metric_version: str | None = None             # None = the active version in metrics_file

    @field_validator("snapshot_ts", "early_snapshot_ts")
    @classmethod
    def _utc(cls, v: datetime | None) -> datetime | None:
        if v is not None and v.tzinfo is None:
            raise ValueError("snapshot timestamps must carry a timezone (use ...Z for UTC)")
        return v

    @model_validator(mode="after")
    def _periods(self) -> DataConfig:
        if self.early_snapshot_ts and self.snapshot_ts and self.early_snapshot_ts >= self.snapshot_ts:
            raise ValueError("early_snapshot_ts must be before snapshot_ts")
        (b0, b1), (c0, c1) = self.base_period, self.comparison_period
        if b0 > b1 or c0 > c1:
            raise ValueError("period start must be <= period end")
        if b1 >= c0:
            raise ValueError("base_period must end before comparison_period starts")
        for name, (a, b) in (("base_period", self.base_period),
                             ("comparison_period", self.comparison_period)):
            if ((b - a).days + 1) % 7:
                raise ValueError(f"{name} must cover whole weeks so weekday seasonality cancels")
        return self


class DiagnosticsConfig(_Strict):
    simpson_grain: Literal["route_type", "site_id"] = "route_type"
    n_boot: int = Field(300, ge=20, le=5000)
    seed: int = 2026
    alpha: float = Field(0.05, gt=0, lt=0.5)
    top_n_segments: int = Field(10, ge=1)
    materiality: float = Field(0.01, ge=0)       # $/package; smaller contributions are called immaterial
    did_min_controls: int = Field(3, ge=1)
    recovery_tol: float = Field(0.01, gt=0)      # $/package; synthetic-truth recovery gate (or 2 SE)


class AnomalyConfig(_Strict):
    seasonal_weeks: int = Field(4, ge=2, le=8)   # same-weekday median of the previous k weeks
    window_days: int = Field(28, ge=14)          # trailing window for median/MAD of residuals
    z_threshold: float = Field(4.5, gt=0)
    false_alert_budget: float = Field(0.01, gt=0, lt=0.5)   # alerts per clean site-day
    reclass_z: float = Field(4.0, gt=0)
    reclass_net_ratio_max: float = Field(0.25, gt=0, lt=1)  # |sum of deviations| / sum |deviations|
    recent_days: int = Field(7, ge=1)
    calibrate_on_clean_sim: bool = True          # measure the false-alert rate on clean synthetic data
    calibration_days: int = Field(140, ge=63)


class AlertConfig(_Strict):
    change_threshold_pct: float = Field(0.02, gt=0)   # alert when |relative change| exceeds this


class SimulationConfig(_Strict):
    seed: int = 7
    n_sites: int = Field(12, ge=6, le=40)
    start_date: date = date(2026, 7, 19)
    n_days: int = Field(112, ge=63)
    scenario: Literal["planted", "clean"] = "planted"
    growth_per_day: float = 0.0015
    route_shift: dict[str, float] = Field(
        default_factory=lambda: {"urban": 0.90, "suburban": 0.98, "rural": 1.18, "same_day": 1.50})
    labor_efficiency: float = -0.06       # network-wide labor $/pkg change, comparison period
    fuel_reprice: float = 0.05            # network-wide fuel $/pkg change (event at ALL sites)
    policy_sites: list[str] = Field(default_factory=lambda: ["S03", "S08"])
    policy_labor_effect: float = 0.12     # labor $/pkg change at policy sites
    reclass_site: str = "S05"
    reclass_share: float = Field(0.40, ge=0, le=1)  # share of fleet cost booked as other
    reclass_days: int = Field(7, ge=0)
    outage_site: str | None = "S12"
    outage_days: int = Field(6, ge=0)
    zero_volume_site: str = "S06"
    zero_volume_days: int = Field(3, ge=0)
    duplicate_rate: float = Field(0.015, ge=0, lt=0.2)
    restatement_rate: float = Field(0.01, ge=0, lt=0.2)
    late_rate: float = Field(0.03, ge=0, lt=0.5)
    n_spikes: int = Field(3, ge=0)
    noise_volume: float = Field(0.05, ge=0)
    noise_cost: float = Field(0.03, ge=0)

    @field_validator("route_shift")
    @classmethod
    def _routes(cls, v: dict[str, float]) -> dict[str, float]:
        if set(v) != set(ROUTE_TYPES) or any(x <= 0 for x in v.values()):
            raise ValueError(f"route_shift needs positive multipliers for exactly {ROUTE_TYPES}")
        return v

    @model_validator(mode="after")
    def _sites(self) -> SimulationConfig:
        ids = {f"S{i:02d}" for i in range(1, self.n_sites + 1)}
        named = [*self.policy_sites, self.reclass_site, self.zero_volume_site]
        if self.outage_site:
            named.append(self.outage_site)
        bad = sorted(set(named) - ids)
        if bad:
            raise ValueError(f"sites {bad} do not exist for n_sites={self.n_sites}")
        if self.outage_site in self.policy_sites:
            raise ValueError("outage_site cannot be a policy site (the DiD would lose a treated unit)")
        return self


class Config(_Strict):
    data: DataConfig = Field(default_factory=DataConfig)
    diagnostics: DiagnosticsConfig = Field(default_factory=DiagnosticsConfig)
    anomaly: AnomalyConfig = Field(default_factory=AnomalyConfig)
    alerting: AlertConfig = Field(default_factory=AlertConfig)
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML config (unknown keys are rejected)."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = Config.model_validate(raw)
    mf = Path(cfg.data.metrics_file)
    if not mf.is_absolute():   # metric definitions live next to the config file
        mf = (Path(path).resolve().parent / mf).resolve()
        cfg = cfg.model_copy(update={"data": cfg.data.model_copy(update={"metrics_file": str(mf)})})
    return cfg
