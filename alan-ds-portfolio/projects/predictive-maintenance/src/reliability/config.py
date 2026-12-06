"""Typed run configuration. Invalid configuration fails before any data is read."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

AI4I_LABEL = "machine_failure"
AI4I_MODE_COLUMNS = ("twf", "hdf", "pwf", "osf", "rnf")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SensorRange(_Strict):
    lo: float
    hi: float

    @model_validator(mode="after")
    def _order(self) -> SensorRange:
        if not self.lo < self.hi:
            raise ValueError("sensor range needs lo < hi")
        return self


def _ai4i_ranges() -> dict[str, SensorRange]:
    return {
        "air_temp_k": SensorRange(lo=285.0, hi=315.0),
        "process_temp_k": SensorRange(lo=295.0, hi=325.0),
        "rpm": SensorRange(lo=1000.0, hi=3000.0),
        "torque_nm": SensorRange(lo=0.0, hi=100.0),
        "tool_wear_min": SensorRange(lo=0.0, hi=300.0),
    }


class AI4IConfig(_Strict):
    """Failure-risk classifier on UCI AI4I 2020 (synthetic in origin)."""

    label: str = AI4I_LABEL
    # The five failure-mode flags are components of the label: they may be used for evaluation only.
    forbidden_features: list[str] = Field(default_factory=lambda: list(AI4I_MODE_COLUMNS))
    features: list[str] = Field(default_factory=lambda: [
        "air_temp_c", "process_temp_c", "temp_diff_c", "rpm", "torque_nm", "tool_wear_min",
        "power_w", "wear_torque", "type_l", "type_m"])
    ranges: dict[str, SensorRange] = Field(default_factory=_ai4i_ranges)
    train_frac: float = Field(0.6, gt=0.2, lt=0.9)
    calib_frac: float = Field(0.2, gt=0.05, lt=0.5)
    min_positives_per_split: int = Field(10, ge=1)
    logistic_l2: float = Field(1.0, ge=0)
    gbm_trees: int = Field(300, ge=1, le=5000)
    gbm_lr: float = Field(0.05, gt=0, le=1)
    gbm_depth: int = Field(3, ge=1, le=8)
    gbm_min_leaf: int = Field(20, ge=1)
    gbm_l2: float = Field(1.0, ge=0)
    gbm_bins: int = Field(64, ge=4, le=255)
    calibration: Literal["platt", "isotonic"] = "isotonic"
    n_calib_bins: int = Field(10, ge=3, le=50)
    rule_tool_wear_min: float = 200.0          # baseline: inspect when tool wear exceeds this
    rule_power_band_w: tuple[float, float] = (3500.0, 9000.0)  # baseline: outside band = risky

    @model_validator(mode="after")
    def _checks(self) -> AI4IConfig:
        if self.train_frac + self.calib_frac >= 0.95:
            raise ValueError("train_frac + calib_frac must leave at least 5% for the test block")
        bad = sorted(set(self.features) & ({self.label, *self.forbidden_features}))
        if bad:
            raise ValueError(f"features may not include the label or failure-mode columns: {bad}")
        lo, hi = self.rule_power_band_w
        if not lo < hi:
            raise ValueError("rule_power_band_w must be (lo, hi) with lo < hi")
        return self


class CMAPSSConfig(_Strict):
    """Remaining-useful-life regression on NASA C-MAPSS FD001 (simulated engines)."""

    rul_cap: int = Field(125, ge=10)
    windows: list[int] = Field(default_factory=lambda: [5, 20])
    nzv_freq_ratio: float = Field(19.0, gt=1)   # near-zero variance (caret rule): most/second-most common
    nzv_unique_pct: float = Field(10.0, gt=0)   # value frequency ratio > this AND % unique values < this
    range_margin: float = Field(0.5, ge=0)      # plausibility envelope: train [min, max] +- margin * range
    range_mad_k: float = Field(8.0, gt=1)       # diagnostic only: how many values a MAD rule would flag
    drop_settings: bool = True                  # FD001 is one operating condition: settings are noise
    val_frac: float = Field(0.2, gt=0.05, lt=0.5)
    ridge_alpha: float = Field(1.0, ge=0)
    gbm_trees: int = Field(300, ge=1, le=5000)
    gbm_lr: float = Field(0.05, gt=0, le=1)
    gbm_depth: int = Field(4, ge=1, le=8)
    gbm_min_leaf: int = Field(30, ge=1)
    gbm_l2: float = Field(1.0, ge=0)
    gbm_bins: int = Field(64, ge=4, le=255)
    alert_rul: int = Field(30, ge=1)            # alert when predicted RUL <= this many cycles
    lead_time: int = Field(10, ge=0)            # a failure is caught if first alert is >= L cycles ahead
    false_alarm_rul: int = Field(80, ge=1)      # an alert while true RUL > this is a false alarm

    @model_validator(mode="after")
    def _checks(self) -> CMAPSSConfig:
        if not self.windows or min(self.windows) < 2:
            raise ValueError("windows must be a non-empty list of sizes >= 2")
        if self.false_alarm_rul <= self.alert_rul:
            raise ValueError("false_alarm_rul must exceed alert_rul")
        if self.lead_time >= self.alert_rul:
            raise ValueError("lead_time must be smaller than alert_rul (otherwise no alert can qualify)")
        return self


class SurvivalConfig(_Strict):
    censor_frac: float = Field(1.0, ge=0, le=1)  # share of engines given an independent observation cut-off
    cox_covariates: list[str] = Field(default_factory=lambda: ["s4", "s11", "s15"])
    baseline_cycles: int = Field(10, ge=1)       # covariates = mean of the first N cycles (baseline)
    cox_l2: float = Field(0.0, ge=0)


class CostConfig(_Strict):
    """Illustrative costs (simulated units, not observed money)."""

    missed_failure: float = Field(5000.0, gt=0)
    inspection: float = Field(250.0, gt=0)
    alert_budget_frac: float = Field(0.02, gt=0, le=0.5)  # share of devices inspectable per period

    @model_validator(mode="after")
    def _ratio(self) -> CostConfig:
        if self.inspection >= self.missed_failure:
            raise ValueError("inspection cost must be below the missed-failure cost or no alert pays")
        return self


class StreamConfig(_Strict):
    """Telemetry simulator used for production-path tests and the shadow-mode demo."""

    n_devices: int = Field(150, ge=2)
    n_steps: int = Field(240, ge=10)
    label_window: int = Field(0, ge=0)           # score label = this process fails within [ts, ts + W]
    label_delay: int = Field(5, ge=1)            # label confirmed only at ts + delay (maintenance record)
    alert_horizon: int = Field(10, ge=1)         # alert is a true alarm if the device fails within H steps
    window: int = Field(5, ge=1)                 # aggregation window (steps)
    score_every: int = Field(1, ge=1)
    budget_per_step: int = Field(3, ge=1)        # inspections per step (mock queue capacity)
    p_missing: float = Field(0.02, ge=0, lt=0.5)
    p_out_of_order: float = Field(0.02, ge=0, lt=0.5)
    p_duplicate: float = Field(0.01, ge=0, lt=0.5)
    p_celsius_device: float = Field(0.1, ge=0, le=1)  # devices that report temperature in deg C
    drift_step: int | None = 160                 # torque drift starts here (None = no drift)
    drift_torque_nm: float = 6.0
    max_clock_skew: int = Field(3, ge=0)         # tolerated lateness in steps before quarantine
    seed: int = 11


class MonitoringConfig(_Strict):
    psi_warn: float = Field(0.1, gt=0)
    psi_alert: float = Field(0.25, gt=0)
    ece_alert: float = Field(0.05, gt=0)
    false_alarm_rate_max: float = Field(0.9, gt=0, le=1)
    min_resolved: int = Field(200, ge=1)

    @model_validator(mode="after")
    def _order(self) -> MonitoringConfig:
        if self.psi_warn >= self.psi_alert:
            raise ValueError("psi_warn must be below psi_alert")
        return self


class Config(_Strict):
    seed: int = 2026
    n_boot: int = Field(500, ge=50, le=20000)
    ai4i: AI4IConfig = Field(default_factory=AI4IConfig)
    cmapss: CMAPSSConfig = Field(default_factory=CMAPSSConfig)
    survival: SurvivalConfig = Field(default_factory=SurvivalConfig)
    costs: CostConfig = Field(default_factory=CostConfig)
    stream: StreamConfig = Field(default_factory=StreamConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)


def load_config(path: str | Path) -> Config:
    """Read YAML and validate it strictly (unknown keys are rejected)."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Config.model_validate(raw)
