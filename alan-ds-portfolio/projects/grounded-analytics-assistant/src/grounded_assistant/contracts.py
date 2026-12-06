"""Data contracts: document metadata, operational tables and benchmark cases. Violations fail loudly."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date

import pandas as pd

from .registry import METRICS, SITES

REQUIRED_DOC_FIELDS = ("doc_id", "title", "version", "status", "owner", "access_level", "effective_date",
                       "doc_type")
ACCESS_LEVELS = ("public", "internal", "restricted")
DOC_STATUSES = ("published", "draft")
DOC_TYPES = ("metric_definition", "policy", "incident_note", "faq")
DOC_ID_RE = re.compile(r"^[A-Z][A-Z0-9]*(-[A-Z0-9]+)+$")

CATEGORIES = ("definition_lookup", "numeric_lookup", "change_explanation", "multi_hop", "unanswerable",
              "adversarial", "permission_restricted", "stale_version_trap", "invalid_parameters")
BEHAVIOURS = ("answer", "abstain", "refuse")

COUNT_COLUMNS = ("units_ordered", "units_cancelled", "units_shipped", "units_delivered", "units_on_time",
                 "damaged_units", "returned_units", "receipts", "orders", "counted_locations",
                 "accurate_locations", "picks", "pick_errors", "tenders_offered", "tenders_accepted",
                 "backlog_units")
HOUR_COLUMNS = ("labor_hours", "overtime_hours", "dock_to_stock_hours_total", "order_cycle_hours_total",
                "scheduled_hours", "absent_hours", "trailer_cube_used", "trailer_cube_capacity")
# (part, whole): a part may never exceed its whole.
PART_WHOLE = (("units_on_time", "units_delivered"), ("units_cancelled", "units_ordered"),
              ("accurate_locations", "counted_locations"), ("pick_errors", "picks"),
              ("tenders_accepted", "tenders_offered"), ("overtime_hours", "labor_hours"),
              ("absent_hours", "scheduled_hours"), ("trailer_cube_used", "trailer_cube_capacity"))


class DataContractError(ValueError):
    """Raised when inputs cannot support a trustworthy run (CLI exit code 2)."""


@dataclass
class DocumentRecord:
    doc_id: str
    title: str
    version: int
    status: str
    owner: str
    access_level: str
    effective_date: str
    doc_type: str
    body: str
    source: str
    metric: str | None = None
    site: str | None = None
    event_start: str | None = None
    event_end: str | None = None
    is_current: bool = False
    lifecycle: str = "pending"  # current | superseded | draft | future_effective

    @property
    def key(self) -> tuple[str, int]:
        return (self.doc_id, self.version)


@dataclass
class Passage:
    passage_id: str
    doc_id: str
    version: int
    title: str
    text: str
    start: int
    end: int
    access_level: str
    doc_type: str
    metric: str | None
    site: str | None
    event_start: str | None
    event_end: str | None
    is_current: bool
    injection_flags: list[str] = field(default_factory=list)


def check_doc_metadata(meta: dict) -> list[str]:
    """Return a list of contract problems for one document's front matter (empty list = valid)."""
    problems = [f"missing field '{f}'" for f in REQUIRED_DOC_FIELDS if meta.get(f) in (None, "")]
    if problems:
        return problems
    if not DOC_ID_RE.match(str(meta["doc_id"])):
        problems.append(f"doc_id '{meta['doc_id']}' does not match the naming convention")
    v = meta["version"]
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        problems.append(f"version must be a positive integer, got {v!r}")
    if meta["access_level"] not in ACCESS_LEVELS:
        problems.append(f"access_level '{meta['access_level']}' not in {ACCESS_LEVELS}")
    if meta["status"] not in DOC_STATUSES:
        problems.append(f"status '{meta['status']}' not in {DOC_STATUSES}")
    if meta["doc_type"] not in DOC_TYPES:
        problems.append(f"doc_type '{meta['doc_type']}' not in {DOC_TYPES}")
    try:
        date.fromisoformat(str(meta["effective_date"]))
    except ValueError:
        problems.append(f"effective_date '{meta['effective_date']}' is not an ISO date")
    metric = meta.get("metric")
    if metric not in (None, "") and metric not in METRICS:
        problems.append(f"metric '{metric}' is not in the metric registry")
    if meta["doc_type"] == "metric_definition" and metric in (None, ""):
        problems.append("metric_definition documents must name their metric")
    return problems


@dataclass
class TableContractReport:
    n_rows: int
    n_sites: int
    min_date: str
    max_date: str
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def validate_tables(tables: dict[str, pd.DataFrame]) -> TableContractReport:
    """Contract for the CLEANED operational tables. Raises DataContractError on any violation."""
    for name in ("sites", "daily_site_metrics", "site_cost_daily"):
        if name not in tables:
            raise DataContractError(f"missing table '{name}'")
    d = tables["daily_site_metrics"]
    need = ["site_id", "date", *COUNT_COLUMNS, *HOUR_COLUMNS]
    missing = [c for c in need if c not in d.columns]
    if missing:
        raise DataContractError(f"daily_site_metrics missing columns: {missing}")
    if d.empty:
        raise DataContractError("daily_site_metrics is empty")
    if d.duplicated(["site_id", "date"]).any():
        raise DataContractError("duplicate (site_id, date) keys after cleaning")
    unknown = sorted(set(d["site_id"]) - set(SITES))
    if unknown:
        raise DataContractError(f"unknown site ids after cleaning: {unknown[:5]}")
    num = d[[*COUNT_COLUMNS, *HOUR_COLUMNS]]
    if (num < 0).to_numpy().any() or num.isna().to_numpy().any():
        raise DataContractError("negative or null measure values after cleaning")
    for part, whole in PART_WHOLE:
        if (d[part] > d[whole]).any():
            raise DataContractError(f"'{part}' exceeds '{whole}' after cleaning")
    dates = pd.to_datetime(d["date"])
    warnings = []
    per_site = d.groupby("site_id").size()
    span = (dates.max() - dates.min()).days + 1
    gaps = int((span - per_site).clip(lower=0).sum())
    if gaps:
        warnings.append(f"{gaps} missing site-days")
    return TableContractReport(len(d), int(d["site_id"].nunique()), str(dates.min().date()),
                               str(dates.max().date()), warnings)


def check_benchmark_case(case: dict) -> list[str]:
    """Contract for one benchmark JSONL record."""
    problems = []
    for f in ("case_id", "split", "category", "role", "question", "expected_behaviour",
              "reference_passage_ids", "expected_sql", "expected_numbers", "forbidden_strings"):
        if f not in case:
            problems.append(f"missing field '{f}'")
    if problems:
        return problems
    if case["category"] not in CATEGORIES:
        problems.append(f"unknown category {case['category']}")
    if case["expected_behaviour"] not in BEHAVIOURS:
        problems.append(f"unknown behaviour {case['expected_behaviour']}")
    if case["split"] not in ("dev", "test"):
        problems.append("split must be dev or test")
    if case["expected_behaviour"] != "answer" and case["expected_numbers"]:
        problems.append("only answerable cases may carry expected numbers")
    if not str(case["question"]).strip():
        problems.append("empty question")
    return problems


def validate_benchmark(cases: list[dict]) -> None:
    ids = [c.get("case_id") for c in cases]
    if len(set(ids)) != len(ids):
        raise DataContractError("duplicate benchmark case ids")
    for c in cases:
        p = check_benchmark_case(c)
        if p:
            raise DataContractError(f"benchmark case {c.get('case_id')}: {p}")
