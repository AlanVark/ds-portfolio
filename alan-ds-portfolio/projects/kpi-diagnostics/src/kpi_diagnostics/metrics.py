"""Versioned metric definitions compiled to duckdb SQL views, plus grain and reconciliation checks."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Literal

import duckdb
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .contracts import DataContractError

ALLOWED_COLUMNS = {"packages", "labor_hours", "labor_cost", "fuel_cost", "fleet_cost", "other_cost",
                   "total_cost", "included", "zero_denominator", "n_batches"}
GRAIN_COLUMNS = {"site_id", "business_date", "route_type"}
_EXPR_CHARS = re.compile(r"^[a-z0-9_+\-*/(). ]+$")
_IDENT = re.compile(r"[a-z_][a-z0-9_]*")
_FILTER = re.compile(r"^(not )?[a-z_]+( (=|<>|>=|<=|>|<) -?[0-9.]+)?$")
_VERSION = re.compile(r"^\d+\.\d+\.\d+$")


def _check_expr(expr: str) -> str:
    if not _EXPR_CHARS.match(expr):
        raise ValueError(f"expression has forbidden characters: {expr!r}")
    bad = sorted({t for t in _IDENT.findall(expr) if t not in ALLOWED_COLUMNS})
    if bad:
        raise ValueError(f"expression references non-whitelisted columns {bad}")
    return expr


class MetricDef(BaseModel):
    """One version of one metric. Frozen: a change is a new version."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(pattern=r"^[a-z_][a-z0-9_]*$")
    version: str
    status: Literal["active", "deprecated"] = "active"
    label: str = ""
    description: str = ""
    type: Literal["ratio"] = "ratio"
    numerator: str
    denominator: str
    components: dict[str, str] = Field(default_factory=dict)
    grain: list[str]
    filters: list[str] = Field(default_factory=list)
    owner: str = ""
    changelog: str = ""

    @field_validator("version")
    @classmethod
    def _semver(cls, v: str) -> str:
        if not _VERSION.match(v):
            raise ValueError("version must be MAJOR.MINOR.PATCH")
        return v

    @field_validator("numerator", "denominator")
    @classmethod
    def _expr(cls, v: str) -> str:
        return _check_expr(v)

    @field_validator("components")
    @classmethod
    def _components(cls, v: dict[str, str]) -> dict[str, str]:
        for k, e in v.items():
            if not _IDENT.fullmatch(k):
                raise ValueError(f"bad component name {k!r}")
            _check_expr(e)
        return v

    @field_validator("filters")
    @classmethod
    def _filters(cls, v: list[str]) -> list[str]:
        for f in v:
            if not _FILTER.match(f):
                raise ValueError(f"filter must be 'flag', 'not flag' or 'column op number': {f!r}")
            col = f.removeprefix("not ").split(" ")[0]
            if col not in ALLOWED_COLUMNS:
                raise ValueError(f"filter column {col!r} is not whitelisted")
        return v

    @model_validator(mode="after")
    def _grain(self) -> MetricDef:
        if set(self.grain) != GRAIN_COLUMNS:
            raise ValueError(f"grain must be exactly {sorted(GRAIN_COLUMNS)}")
        return self

    @property
    def view_prefix(self) -> str:
        return f"v_{self.name}_v{self.version.replace('.', '_')}"

    def definition_hash(self) -> str:
        """sha256 of the canonical definition (excluding free text), first 12 hex chars."""
        core = self.model_dump(include={"name", "version", "numerator", "denominator", "components",
                                        "grain", "filters"})
        return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:12]


def load_metrics(path: str | Path) -> list[MetricDef]:
    """Load all metric versions; (name, version) must be unique and each name has <= 1 active version."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    defs = [MetricDef.model_validate(m) for m in raw.get("metrics", [])]
    keys = [(d.name, d.version) for d in defs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate (name, version) in metric definitions")
    for name in {d.name for d in defs}:
        if sum(d.name == name and d.status == "active" for d in defs) > 1:
            raise ValueError(f"metric {name} has more than one active version")
    return defs


def select_metric(defs: list[MetricDef], name: str, version: str | None = None) -> MetricDef:
    """Pick a metric by name and version (default: the active version)."""
    cands = [d for d in defs if d.name == name and (version is None and d.status == "active"
                                                      or d.version == version)]
    if not cands:
        raise ValueError(f"no metric {name!r} with version {version or 'active'}")
    return cands[0]


def metric_sql(m: MetricDef) -> list[str]:
    """The CREATE VIEW statements that define a metric version over table fact_daily."""
    where = " AND ".join(f"({f})" for f in m.filters) or "TRUE"
    comps = "".join(f", ({e}) AS comp_{k}" for k, e in m.components.items())
    sums = "".join(f", SUM(comp_{k}) AS comp_{k}" for k in m.components)
    p = m.view_prefix
    return [
        f"CREATE OR REPLACE VIEW {p}_base AS SELECT site_id, business_date, route_type, period, "
        f"({m.numerator}) AS num, ({m.denominator}) AS den{comps} FROM fact_daily WHERE {where}",
        f"CREATE OR REPLACE VIEW {p}_segment_period AS SELECT period, site_id, route_type, "
        f"SUM(num) AS num, SUM(den) AS den, SUM(num) / NULLIF(SUM(den), 0) AS value{sums} "
        f"FROM {p}_base GROUP BY period, site_id, route_type",
        f"CREATE OR REPLACE VIEW {p}_total_period AS SELECT period, SUM(num) AS num, SUM(den) AS den, "
        f"SUM(num) / NULLIF(SUM(den), 0) AS value{sums} FROM {p}_base GROUP BY period",
        f"CREATE OR REPLACE VIEW {p}_daily_site AS SELECT site_id, business_date, period, SUM(num) AS num, "
        f"SUM(den) AS den, SUM(num) / NULLIF(SUM(den), 0) AS value{sums} "
        f"FROM {p}_base GROUP BY site_id, business_date, period",
    ]


class MetricStore:
    """A duckdb connection holding the cleaned grain table and compiled metric views."""

    def __init__(self, daily: pd.DataFrame):
        self.con = duckdb.connect(":memory:")
        self.con.register("fact_daily_df", daily)
        self.con.execute("CREATE TABLE fact_daily AS SELECT * FROM fact_daily_df")
        self.compiled: dict[str, MetricDef] = {}

    def compile(self, m: MetricDef) -> None:
        for stmt in metric_sql(m):
            self.con.execute(stmt)
        self.compiled[m.view_prefix] = m

    def query(self, sql: str) -> pd.DataFrame:
        return self.con.execute(sql).df()

    def grain_check(self) -> dict:
        """Count keys that occur more than once at the declared grain (must be zero)."""
        dup = self.con.execute(
            "SELECT COUNT(*) FROM (SELECT site_id, business_date, route_type, COUNT(*) c FROM fact_daily "
            "GROUP BY 1, 2, 3 HAVING COUNT(*) > 1)").fetchone()[0]
        return {"grain": "site_id x business_date x route_type", "duplicate_keys": int(dup),
                "passed": int(dup) == 0}

    def segment_period(self, m: MetricDef) -> pd.DataFrame:
        return self.query(f"SELECT * FROM {m.view_prefix}_segment_period WHERE period IN "
                          "('base', 'comparison') ORDER BY period, site_id, route_type")

    def total_period(self, m: MetricDef) -> pd.DataFrame:
        return self.query(f"SELECT * FROM {m.view_prefix}_total_period ORDER BY period")

    def daily_site(self, m: MetricDef) -> pd.DataFrame:
        return self.query(f"SELECT * FROM {m.view_prefix}_daily_site ORDER BY site_id, business_date")

    def reconcile(self, m: MetricDef, tol: float = 1e-6) -> dict:
        """Sum of segments = total; components sum to numerator; total = ratio of sums, not mean of ratios."""
        p = m.view_prefix
        seg = self.query(f"SELECT period, SUM(num) num, SUM(den) den, SUM(num) / NULLIF(SUM(den), 0) ros, "
                         f"AVG(value) mor FROM {p}_segment_period GROUP BY period")
        tot = self.query(f"SELECT period, num, den, value FROM {p}_total_period")
        j = seg.merge(tot, on="period", suffixes=("_seg", "_tot"))
        out = {"checks": [], "passed": True}
        for _, r in j.iterrows():
            ok_num = abs(r["num_seg"] - r["num_tot"]) <= tol * max(1.0, abs(r["num_tot"]))
            ok_den = abs(r["den_seg"] - r["den_tot"]) <= tol * max(1.0, abs(r["den_tot"]))
            ok_ratio = abs(r["ros"] - r["value"]) <= tol * max(1.0, abs(r["value"]))
            out["checks"].append({"period": r["period"], "segments_sum_to_total_numerator": bool(ok_num),
                                  "segments_sum_to_total_denominator": bool(ok_den),
                                  "total_is_ratio_of_sums": bool(ok_ratio),
                                  "ratio_of_sums": float(r["value"]),
                                  "mean_of_segment_ratios": float(r["mor"])})
            out["passed"] &= bool(ok_num and ok_den and ok_ratio)
        if m.components:
            cs = " + ".join(f"comp_{k}" for k in m.components)
            gap = self.con.execute(f"SELECT MAX(ABS(num - ({cs}))) FROM {p}_base").fetchone()[0] or 0.0
            out["components_sum_to_numerator"] = bool(gap <= tol * 1e3)
            out["passed"] &= out["components_sum_to_numerator"]
        return out


def require_checks(grain: dict, recon: dict) -> None:
    """Fail the run if the grain or reconciliation checks fail (numbers would not add up)."""
    if not grain["passed"]:
        raise DataContractError(f"grain check failed: {grain['duplicate_keys']} duplicate keys")
    if not recon["passed"]:
        raise DataContractError(f"reconciliation failed: {recon}")
