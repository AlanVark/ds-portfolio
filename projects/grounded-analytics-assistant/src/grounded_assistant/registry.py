"""Metric, site and role registry shared by the data generator, query tool, planner and generators.

SQL expressions here are trusted, reviewed code. User text never reaches them: the query tool only
accepts a metric *name* that is validated against this allowlist, then substitutes the expression.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

ROLE_ACCESS = {
    "analyst": ("public", "internal"),
    "finance": ("public", "internal", "restricted"),
}
ROLE_RANK = {"analyst": 1, "finance": 2}

SITES = {
    "DC01": "north", "DC02": "north", "DC03": "south", "DC04": "south",
    "DC05": "east", "DC06": "east", "DC07": "west", "DC08": "west",
}
REGIONS = ("north", "south", "east", "west")
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december")


@dataclass(frozen=True)
class MetricSpec:
    name: str
    label: str
    numerator: str
    denominator: str
    unit: str  # pct | per_hour | hours | usd | units
    doc_id: str
    synonyms: tuple[str, ...]
    num_label: str
    den_label: str
    required_role: str = "analyst"
    table: str = "daily_site_metrics"


def _m(name, label, num, den, unit, doc_id, syn, num_label, den_label, role="analyst",
       table="daily_site_metrics") -> MetricSpec:
    return MetricSpec(name, label, num, den, unit, doc_id, syn, num_label, den_label, role, table)


METRICS: dict[str, MetricSpec] = {m.name: m for m in [
    _m("on_time_delivery_rate", "on-time delivery rate", "SUM(units_on_time)", "SUM(units_delivered)",
       "pct", "DEF-OTD", ("on-time delivery rate", "on time delivery rate", "on-time delivery", "otd"),
       "units delivered on time", "units delivered"),
    _m("fill_rate", "fill rate", "SUM(units_shipped)", "SUM(units_ordered - units_cancelled)", "pct",
       "DEF-FILL-RATE", ("fill rate",), "units shipped", "units ordered net of cancellations"),
    _m("units_per_labor_hour", "units per labor hour", "SUM(units_shipped)", "SUM(labor_hours)",
       "per_hour", "DEF-UPLH", ("units per labor hour", "uplh", "labor productivity"),
       "units shipped", "paid labor hours"),
    _m("overtime_share", "overtime share", "SUM(overtime_hours)", "SUM(labor_hours)", "pct",
       "DEF-OVERTIME-SHARE", ("overtime share",), "overtime hours", "paid labor hours"),
    _m("damage_rate", "damage rate", "SUM(damaged_units)", "SUM(units_shipped)", "pct",
       "DEF-DAMAGE-RATE", ("damage rate",), "damaged units", "units shipped"),
    _m("return_rate", "return rate", "SUM(returned_units)", "SUM(units_shipped)", "pct",
       "DEF-RETURN-RATE", ("return rate",), "returned units", "units shipped"),
    _m("cost_per_unit", "cost per unit", "SUM(total_cost)", "SUM(units_shipped)", "usd",
       "DEF-COST-PER-UNIT", ("cost per unit",), "total cost", "units shipped", "finance",
       "site_cost_daily"),
    _m("dock_to_stock_hours", "dock-to-stock time", "SUM(dock_to_stock_hours_total)", "SUM(receipts)",
       "hours", "DEF-DOCK-TO-STOCK", ("dock-to-stock time", "dock to stock time", "dock to stock"),
       "dock-to-stock hours", "receipts"),
    _m("order_cycle_time_hours", "order cycle time", "SUM(order_cycle_hours_total)", "SUM(orders)",
       "hours", "DEF-ORDER-CYCLE-TIME", ("order cycle time",), "order cycle hours", "orders"),
    _m("inventory_accuracy", "inventory accuracy", "SUM(accurate_locations)", "SUM(counted_locations)",
       "pct", "DEF-INVENTORY-ACCURACY", ("inventory accuracy",), "accurate locations",
       "counted locations"),
    _m("pick_accuracy", "pick accuracy", "SUM(picks - pick_errors)", "SUM(picks)", "pct",
       "DEF-PICK-ACCURACY", ("pick accuracy",), "error-free picks", "picks"),
    _m("trailer_utilization", "trailer utilization", "SUM(trailer_cube_used)",
       "SUM(trailer_cube_capacity)", "pct", "DEF-TRAILER-UTILIZATION", ("trailer utilization",),
       "trailer cube used", "trailer cube capacity"),
    _m("tender_acceptance_rate", "tender acceptance rate", "SUM(tenders_accepted)",
       "SUM(tenders_offered)", "pct", "DEF-TENDER-ACCEPTANCE",
       ("tender acceptance rate", "tender acceptance"), "loads accepted", "loads tendered"),
    _m("absenteeism_rate", "absenteeism rate", "SUM(absent_hours)", "SUM(scheduled_hours)", "pct",
       "DEF-ABSENTEEISM", ("absenteeism rate", "absenteeism"), "absent hours", "scheduled hours"),
    _m("backlog_units", "backlog", "SUM(backlog_units)", "COUNT(*)", "units", "DEF-BACKLOG",
       ("backlog units", "backlog"), "end-of-day backlog units", "days"),
]}


def role_allows(role: str, access_level: str) -> bool:
    """True if `role` may read evidence at `access_level`."""
    return access_level in ROLE_ACCESS.get(role, ())


def _reg_norm(text: str) -> str:
    return " " + re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip() + " "


_SYNONYMS = sorted(((_reg_norm(s), m.name) for m in METRICS.values() for s in m.synonyms),
                   key=lambda x: -len(x[0]))


def find_metric(text: str) -> str | None:
    """Longest-synonym match of a registered metric in free text (None if no metric is named)."""
    t = _reg_norm(text)
    for syn, name in _SYNONYMS:
        if syn in t:
            return name
    return None


def role_satisfies(role: str, required: str) -> bool:
    return ROLE_RANK.get(role, 0) >= ROLE_RANK.get(required, 99)


def display_value(value: float, unit: str) -> str:
    """Format a metric value the way every generator writes it (the numeric checker relies on it)."""
    if unit == "pct":
        return f"{value * 100:.1f}%"
    if unit == "usd":
        return f"${value:.2f}"
    if unit == "hours":
        return f"{value:.1f} hours"
    if unit == "per_hour":
        return f"{value:.1f} units per labor hour"
    return f"{value:,.0f} units"


def display_delta(delta: float, unit: str) -> str:
    if unit == "pct":
        return f"{delta * 100:+.1f} percentage points"
    if unit == "usd":
        return f"{delta:+.2f} dollars"
    if unit == "hours":
        return f"{delta:+.1f} hours"
    if unit == "per_hour":
        return f"{delta:+.1f} units per labor hour"
    return f"{delta:+,.0f} units"
