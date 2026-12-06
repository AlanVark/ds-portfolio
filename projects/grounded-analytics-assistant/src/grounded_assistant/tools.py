"""Read-only query tool: allowlisted, parameterised SQL templates with strict parameter validation.

There is no free-form SQL path. A caller names a template and passes parameters; every parameter is
type-checked against the template's spec (allowed values, ISO dates inside the data window, integer
ranges, maximum span). Values are bound as SQL parameters, never interpolated. The only interpolated
fragments are metric expressions taken from the reviewed registry after the metric NAME is validated.
The DuckDB connection is opened read_only, and every query has a row cap and a time limit.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from .config import ToolConfig
from .registry import METRICS, REGIONS, SITES, role_satisfies

_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_FORBIDDEN_SQL = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|copy|pragma|install|load|"
                            r"export|import|call|set)\b", re.I)



def _tools_fill(template: str, **values: str) -> str:
    """Fill ``{name}`` placeholders by plain substitution (no ``str.format`` semantics)."""
    out = template
    for key, val in values.items():
        out = out.replace("{" + key + "}", str(val))
    return out

class ToolError(Exception):
    """Base class for query-tool failures."""


class ToolParameterError(ToolError):
    """A parameter failed validation (unknown template, wrong type, value not allowed, bad date range)."""


class ToolPermissionError(ToolError):
    """The caller's role may not read this data."""


class ToolTimeoutError(ToolError):
    """The query exceeded its time budget."""


@dataclass(frozen=True)
class ParamSpec:
    name: str
    kind: str  # enum | date | int
    allowed: tuple = ()
    min_value: int | None = None
    max_value: int | None = None


@dataclass(frozen=True)
class SqlTemplate:
    name: str
    sql: str
    params: tuple[ParamSpec, ...]
    description: str
    uses_metric: bool = True


_METRIC = ParamSpec("metric", "enum", tuple(METRICS))
_SITE = ParamSpec("site_id", "enum", tuple(SITES))
_REGION = ParamSpec("region", "enum", REGIONS)
_START = ParamSpec("start_date", "date")
_END = ParamSpec("end_date", "date")

TEMPLATES: dict[str, SqlTemplate] = {t.name: t for t in [
    SqlTemplate("metric_by_site_period",
                "SELECT {num} AS numerator, {den} AS denominator, COUNT(*) AS n_days FROM {table} "
                "WHERE site_id = ? AND date BETWEEN ? AND ?",
                (_METRIC, _SITE, _START, _END), "Metric numerator/denominator for one site and date range."),
    SqlTemplate("metric_by_region_period",
                "SELECT {num} AS numerator, {den} AS denominator, COUNT(*) AS n_days FROM {table} AS t "
                "JOIN sites AS s ON t.site_id = s.site_id WHERE s.region = ? AND t.date BETWEEN ? AND ?",
                (_METRIC, _REGION, _START, _END), "Metric for all sites in one region and date range."),
    SqlTemplate("site_lookup", "SELECT site_id, region, site_type FROM sites WHERE site_id = ?",
                (_SITE,), "Region and type of one site.", uses_metric=False),
    SqlTemplate("top_sites_by_metric",
                "SELECT site_id, {num} AS numerator, {den} AS denominator, "
                "CAST({num} AS DOUBLE) / NULLIF({den}, 0) AS value FROM {table} "
                "WHERE date BETWEEN ? AND ? GROUP BY site_id ORDER BY value DESC, site_id LIMIT ?",
                (_METRIC, _START, _END, ParamSpec("n", "int", min_value=1, max_value=len(SITES))),
                "Sites ranked by metric value (highest first)."),
]}
for _tool_tmpl in TEMPLATES.values():  # defence in depth: templates themselves must be read-only SELECTs
    if not _tool_tmpl.sql.lstrip().upper().startswith("SELECT") or _FORBIDDEN_SQL.search(_tool_tmpl.sql):
        raise RuntimeError(f"template {_tool_tmpl.name} is not a read-only SELECT")


@dataclass
class ToolResult:
    template: str
    params: dict
    rows: list[dict]
    truncated: bool
    elapsed_ms: float
    unit: str | None = None
    derived: dict = field(default_factory=dict)

    def values(self) -> list[float]:
        out = [float(v) for r in self.rows for v in r.values()
               if isinstance(v, (int, float)) and not isinstance(v, bool)]
        return out + [float(v) for v in self.derived.values()]

    def entities(self) -> set[str]:
        ents = {str(v) for v in self.params.values() if isinstance(v, str)}
        return ents | {str(v) for r in self.rows for v in r.values() if isinstance(v, str)}


def build_warehouse(tables: dict[str, pd.DataFrame], path: str | Path) -> Path:
    """Write cleaned tables to a DuckDB file (the only write the system ever performs, at build time)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = duckdb.connect(str(path))
    try:
        for name, df in tables.items():
            frame = df.copy()
            for c in frame.columns:
                if c == "date":
                    frame[c] = pd.to_datetime(frame[c]).dt.date.astype(str)
                elif not pd.api.types.is_numeric_dtype(frame[c]):
                    frame[c] = frame[c].astype(str).astype(object)
            con.register("_frame", frame)
            select = "SELECT * REPLACE (CAST(date AS DATE) AS date) FROM _frame" if "date" in frame.columns \
                else "SELECT * FROM _frame"
            con.execute(f"CREATE TABLE {name} AS {select}")  # nosec B608 - table names are code constants
            con.unregister("_frame")
    finally:
        con.close()
    return path


class QueryTool:
    """The assistant's only door to data. Read-only, allowlisted, bounded."""

    def __init__(self, db_path: str | Path, cfg: ToolConfig):
        self.cfg = cfg
        self._con = duckdb.connect(str(db_path), read_only=True)
        lo, hi = self._con.execute("SELECT MIN(date), MAX(date) FROM daily_site_metrics").fetchone()
        self.min_date, self.max_date = lo, hi
        self._lock = threading.Lock()

    def close(self) -> None:
        self._con.close()

    # ---------------------------------------------------------------- validation
    def validate(self, template: str, params: dict) -> dict:
        """Return coerced parameters or raise ToolParameterError. Unknown or missing keys are rejected."""
        if not isinstance(template, str) or template not in TEMPLATES:
            raise ToolParameterError(f"unknown template {template!r}")
        spec = TEMPLATES[template]
        if not isinstance(params, dict):
            raise ToolParameterError("params must be a mapping")
        names = {p.name for p in spec.params}
        extra, missing = sorted(set(params) - names), sorted(names - set(params))
        if extra or missing:
            raise ToolParameterError(f"parameter mismatch for {template}: extra={extra} missing={missing}")
        out: dict = {}
        for p in spec.params:
            v = params[p.name]
            if p.kind == "enum":
                if not isinstance(v, str) or v not in p.allowed:
                    raise ToolParameterError(f"{p.name}={v!r} is not an allowed value")
                out[p.name] = v
            elif p.kind == "date":
                if not isinstance(v, str) or not _ISO.match(v):
                    raise ToolParameterError(f"{p.name}={v!r} must be an ISO date YYYY-MM-DD")
                try:
                    d = date.fromisoformat(v)
                except ValueError as exc:
                    raise ToolParameterError(f"{p.name}={v!r} is not a valid calendar date") from exc
                if not (self.min_date <= d <= self.max_date):
                    raise ToolParameterError(
                        f"{p.name}={v} is outside the available data ({self.min_date} to {self.max_date})")
                out[p.name] = d
            elif p.kind == "int":
                if not isinstance(v, int) or isinstance(v, bool) or not (p.min_value <= v <= p.max_value):
                    raise ToolParameterError(f"{p.name}={v!r} must be an integer in "
                                             f"[{p.min_value}, {p.max_value}]")
                out[p.name] = v
        if "start_date" in out:
            if out["start_date"] > out["end_date"]:
                raise ToolParameterError("start_date is after end_date")
            span = (out["end_date"] - out["start_date"]).days + 1
            if span > self.cfg.max_span_days:
                raise ToolParameterError(f"date span of {span} days exceeds {self.cfg.max_span_days}")
        return out

    # ---------------------------------------------------------------- execution
    def run(self, template: str, params: dict, role: str = "analyst") -> ToolResult:
        """Validate, check permission, execute with row and time limits."""
        p = self.validate(template, params)
        spec = TEMPLATES[template]
        unit, sql = None, spec.sql
        if spec.uses_metric:
            m = METRICS[p["metric"]]
            if not role_satisfies(role, m.required_role):
                raise ToolPermissionError(f"metric {m.name} requires role '{m.required_role}'")
            sql = _tools_fill(sql, num=m.numerator, den=m.denominator, table=m.table)
            unit = m.unit
        args = [v for k, v in p.items() if k != "metric"]
        bounded = f"SELECT * FROM ({sql}) AS q LIMIT {int(self.cfg.max_rows) + 1}"  # nosec B608
        t0 = time.perf_counter()
        with self._lock:
            timer = threading.Timer(self.cfg.timeout_s, self._con.interrupt)
            timer.start()
            try:
                cur = self._con.execute(bounded, args)
                cols = [c[0] for c in cur.description]
                raw = cur.fetchall()
            except duckdb.Error as exc:
                if "interrupt" in str(exc).lower() or isinstance(exc, getattr(duckdb, "InterruptException",
                                                                              ())):
                    raise ToolTimeoutError(f"query exceeded {self.cfg.timeout_s}s") from exc
                raise ToolError("query failed") from exc
            finally:
                timer.cancel()
        elapsed = (time.perf_counter() - t0) * 1000
        if elapsed > self.cfg.timeout_s * 1000:
            raise ToolTimeoutError(f"query took {elapsed:.0f} ms (limit {self.cfg.timeout_s * 1000:.0f} ms)")
        rows = [{c: (int(v) if isinstance(v, int) else v) for c, v in zip(cols, r, strict=True)} for r in raw]
        truncated = len(rows) > self.cfg.max_rows
        rows = rows[: self.cfg.max_rows]
        for r in rows:
            if "numerator" in r and "value" not in r:
                den = float(r["denominator"] or 0)
                r["value"] = float(r["numerator"]) / den if den else None
        clean_params = {k: (v.isoformat() if isinstance(v, date) else v) for k, v in p.items()}
        return ToolResult(template, clean_params, rows, truncated, elapsed, unit)
