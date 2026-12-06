"""Typed run configuration. Invalid configuration fails before any data is read."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(_Strict):
    transactions_path: str = "data/raw/online_retail_II.csv.gz"
    hillstrom_path: str = "data/raw/hillstrom.csv"
    sheet_boundary_gap_days: float = Field(1.0, gt=0)


DEFAULT_NON_PRODUCT = ["POST", "DOT", "M", "m", "C2", "C3", "D", "S", "B", "BANK CHARGES", "ADJUST",
                       "ADJUST2", "AMAZONFEE", "PADS", "CRUK", "GIFT"]


class CleaningConfig(_Strict):
    non_product_codes: list[str] = Field(default_factory=lambda: list(DEFAULT_NON_PRODUCT))
    non_product_patterns: list[str] = Field(default_factory=lambda: ["^TEST", "^gift_0001"])
    max_line_quantity: int = Field(10_000, ge=100)
    country_map: dict[str, str] = Field(default_factory=lambda: {
        "EIRE": "Ireland", "RSA": "South Africa", "USA": "United States", "Unspecified": "Unknown",
        "European Community": "Unknown", "Korea": "South Korea"})


class PrivacyConfig(_Strict):
    salt_env: str = "CHURN_ID_SALT"
    demo_salt: str = "public-portfolio-demo-salt"  # demo only; production sets the env variable
    hash_chars: int = Field(16, ge=8, le=64)


class SnapshotConfig(_Strict):
    first_asof: date = date(2010, 3, 1)
    freq_months: int = Field(1, ge=1, le=6)
    horizon_days: int = Field(90, ge=7)
    active_window_days: int = Field(365, ge=30)
    tenure_cap_days: int = Field(365, ge=30)  # early snapshots cannot see older tenure (data starts 2009-12)


class SplitConfig(_Strict):
    n_test_snapshots: int = Field(4, ge=1)
    n_calib_snapshots: int = Field(2, ge=1)
    group_holdout_share: float = Field(0.3, gt=0, lt=1)


class FeatureConfig(_Strict):
    top_countries: int = Field(6, ge=1, le=30)
    forbidden_features: list[str] = Field(default_factory=lambda: ["customer_key", "churned", "asof",
                                                                   "Customer ID", "next_purchase_days"])


class LogisticConfig(_Strict):
    l2: float = Field(1.0, ge=0)
    max_iter: int = Field(50, ge=1)
    tol: float = Field(1e-8, gt=0)


class ForestConfig(_Strict):
    n_trees: int = Field(60, ge=1)
    max_depth: int = Field(8, ge=1, le=16)
    min_leaf: int = Field(20, ge=1)
    max_features: float = Field(0.5, gt=0, le=1)
    sample_frac: float = Field(0.7, gt=0, le=1)
    n_bins: int = Field(32, ge=4, le=255)


class GBMConfig(_Strict):
    n_trees: int = Field(200, ge=1)
    learning_rate: float = Field(0.05, gt=0, le=1)
    max_depth: int = Field(4, ge=1, le=12)
    min_leaf: int = Field(50, ge=1)
    l2: float = Field(1.0, ge=0)
    subsample: float = Field(0.8, gt=0, le=1)
    n_bins: int = Field(64, ge=4, le=255)


class ModelConfig(_Strict):
    class_weight: Literal["balanced", "none"] = "balanced"
    seed: int = 2026
    champion_metric: Literal["pr_auc", "roc_auc", "brier"] = "pr_auc"
    logistic: LogisticConfig = Field(default_factory=LogisticConfig)
    forest: ForestConfig = Field(default_factory=ForestConfig)
    gbm: GBMConfig = Field(default_factory=GBMConfig)


class CalibrationConfig(_Strict):
    method: Literal["auto", "platt", "isotonic"] = "auto"
    n_bins: int = Field(10, ge=3, le=50)


class EvaluationConfig(_Strict):
    top_k_fracs: list[float] = Field(default_factory=lambda: [0.05, 0.1, 0.2, 0.3])
    n_boot: int = Field(200, ge=20, le=5000)
    alpha: float = Field(0.05, gt=0, lt=0.5)

    @model_validator(mode="after")
    def _fracs(self) -> EvaluationConfig:
        if not self.top_k_fracs or any(not 0 < f < 1 for f in self.top_k_fracs):
            raise ValueError("top_k_fracs must be non-empty and each in (0, 1)")
        return self


class ExplainConfig(_Strict):
    n_permutations: int = Field(32, ge=4)
    n_background: int = Field(100, ge=10)
    n_global_sample: int = Field(200, ge=10)
    top_reasons: int = Field(3, ge=1, le=10)


class DecisionConfig(_Strict):
    budget_offers: int = Field(500, ge=1)
    cost_per_offer: float = Field(5.0, ge=0)          # illustrative assumption
    assumed_save_rate: float = Field(0.10, ge=0, le=1)  # illustrative until an experiment measures it
    margin_rate: float = Field(0.25, gt=0, le=1)       # illustrative gross margin on 12-month spend
    holdout_share: float = Field(0.2, gt=0, lt=1)      # random control inside the selected group
    min_p_churn: float = Field(0.0, ge=0, lt=1)


class UpliftGBMConfig(_Strict):
    n_trees: int = Field(60, ge=1)
    learning_rate: float = Field(0.05, gt=0, le=1)
    max_depth: int = Field(2, ge=1, le=8)
    min_leaf: int = Field(500, ge=1)
    l2: float = Field(5.0, ge=0)
    subsample: float = Field(0.8, gt=0, le=1)
    n_bins: int = Field(32, ge=4, le=255)


class UpliftConfig(_Strict):
    treatment_arm: str = "Mens E-Mail"
    control_arm: str = "No E-Mail"
    outcome: Literal["visit", "conversion"] = "visit"
    holdout_share: float = Field(0.5, gt=0, lt=1)
    budget_frac: float = Field(0.2, gt=0, lt=1)
    n_boot: int = Field(200, ge=20)
    seed: int = 11
    gbm: UpliftGBMConfig = Field(default_factory=UpliftGBMConfig)

    @model_validator(mode="after")
    def _arms(self) -> UpliftConfig:
        if self.treatment_arm == self.control_arm:
            raise ValueError("treatment_arm and control_arm must differ")
        return self


class ExperimentConfig(_Strict):
    alpha: float = Field(0.05, gt=0, lt=0.5)
    power: float = Field(0.8, gt=0.5, lt=1)
    relative_mde: float = Field(0.10, gt=0, lt=1)
    srm_p_min: float = Field(0.001, gt=0, lt=0.5)


class MonitoringConfig(_Strict):
    psi_warn: float = Field(0.10, gt=0)
    psi_alert: float = Field(0.25, gt=0)
    psi_bins: int = Field(10, ge=3, le=50)
    max_unknown_category_rate: float = Field(0.05, ge=0, le=1)
    max_staleness_days: int = Field(35, ge=1)

    @model_validator(mode="after")
    def _order(self) -> MonitoringConfig:
        if self.psi_alert <= self.psi_warn:
            raise ValueError("psi_alert must be greater than psi_warn")
        return self


class SyntheticConfig(_Strict):
    n_customers: int = Field(1500, ge=50)
    start: date = date(2009, 12, 1)
    end: date = date(2011, 12, 9)
    dirty_rows: bool = True
    seed: int = 7
    n_hillstrom: int = Field(20000, ge=500)


class Config(_Strict):
    data: DataConfig = Field(default_factory=DataConfig)
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    snapshots: SnapshotConfig = Field(default_factory=SnapshotConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    models: ModelConfig = Field(default_factory=ModelConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    explain: ExplainConfig = Field(default_factory=ExplainConfig)
    decision: DecisionConfig = Field(default_factory=DecisionConfig)
    uplift: UpliftConfig = Field(default_factory=UpliftConfig)
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    synthetic: SyntheticConfig = Field(default_factory=SyntheticConfig)

    @model_validator(mode="after")
    def _cross(self) -> Config:
        if self.synthetic.start >= self.synthetic.end:
            raise ValueError("synthetic.start must be before synthetic.end")
        if self.snapshots.first_asof <= self.synthetic.start:
            raise ValueError("snapshots.first_asof must leave some history after the data start")
        return self


def load_config(path: str | Path) -> Config:
    """Read a YAML file and validate it strictly (unknown keys are rejected)."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Config.model_validate(raw)
