"""Deterministic question planner: intent, metric, site/region, periods and the tool calls they imply.

The planner never writes SQL. It only proposes (template, params) pairs; the query tool validates them.
An LLM planner could replace this module behind the same Plan contract.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date

from .registry import MONTHS, REGIONS, find_metric

_PL_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_PL_SITE = re.compile(r"\bDC\d{2}\b", re.I)
_PL_MONTH = re.compile(r"\b(" + "|".join(MONTHS) + r")\b(?:\s+(\d{4}))?", re.I)
_PL_YEAR = re.compile(r"\b(20\d{2})\b")
_PL_REGION_WORD = re.compile(r"\b([a-z]+)\s+region\b", re.I)
_PL_NOT_REGION = {"the", "that", "its", "which", "same", "each", "every", "s", "a", "whole", "entire", "this"}
_PL_CHANGE = re.compile(r"\b(why|change|changed|movement|moved|move|explain|drop|dropped|rise|rose|"
                        r"increase|increased|decrease|decreased|fell|shift)\b", re.I)
_PL_TOP = re.compile(r"\b(which site|which dc|highest|lowest|best|worst|led|top)\b", re.I)
_PL_DEF = re.compile(r"\b(define|defined|definition|calculate|calculated|compute|computed|measure|measured|"
                     r"measures|mean|means|include|included|includes|exclude|excluded|count|counted|counts|"
                     r"denominator|numerator|based|start|starts|attributed)\b", re.I)


@dataclass
class Period:
    start: str
    end: str
    label: str


@dataclass
class Plan:
    intent: str
    metric: str | None
    sites: list[str] = field(default_factory=list)
    region: str | None = None
    periods: list[Period] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    @property
    def needs_numbers(self) -> bool:
        return self.intent in ("numeric", "change", "multi_hop_region", "multi_hop_top")


def _month_period(month_name: str, year: int) -> Period:
    m = MONTHS.index(month_name.lower()) + 1
    last = calendar.monthrange(year, m)[1]
    return Period(f"{year}-{m:02d}-01", f"{year}-{m:02d}-{last:02d}", f"{month_name.capitalize()} {year}")


def parse_question(question: str, default_year: int = 2026) -> Plan:
    """Map a natural-language question to a Plan. Unparseable parameters become `issues`."""
    q = question.strip()
    metric = find_metric(q)
    sites = list(dict.fromkeys(s.upper() for s in _PL_SITE.findall(q)))
    region = next((r for r in REGIONS if re.search(rf"\b{r}\b\s+region\b|\bregion\s+{r}\b", q, re.I)), None)
    issues: list[str] = []
    for w in _PL_REGION_WORD.findall(q):
        if w.lower() not in _PL_NOT_REGION and w.lower() not in REGIONS:
            issues.append(f"unknown region '{w}'")

    periods: list[Period] = []
    isos = _PL_ISO.findall(q)
    if isos:
        strs = ["-".join(t) for t in isos]
        for s in strs:
            try:
                date.fromisoformat(s)
            except ValueError:
                issues.append(f"invalid date '{s}'")
        if len(strs) >= 2 and not any(i.startswith("invalid date") for i in issues):
            periods.append(Period(strs[0], strs[1], f"{strs[0]} to {strs[1]}"))
        elif len(strs) == 1 and not issues:
            periods.append(Period(strs[0], strs[0], strs[0]))
    else:
        months = _PL_MONTH.findall(q)
        years = [int(y) for y in _PL_YEAR.findall(q)]
        year_fallback = years[-1] if years else default_year
        for name, y in months:
            periods.append(_month_period(name, int(y) if y else year_fallback))

    has_place = bool(sites or region or any(i.startswith("unknown region") for i in issues))
    if metric and sites and re.search(r"\bregion\b", q, re.I) and not region:
        intent = "multi_hop_region"
    elif metric and _PL_TOP.search(q) and not sites:
        intent = "multi_hop_top"
    elif metric and has_place and len(periods) >= 2 and _PL_CHANGE.search(q):
        intent = "change"
    elif metric and has_place:
        intent = "numeric"
    elif not metric and has_place and periods:
        intent = "numeric_unknown_metric"
    elif metric and _PL_DEF.search(q):
        intent = "definition"
    elif metric and re.match(r"^\s*what\s+(is|does)\s+(the\s+)?[\w\s-]+\??\s*$", q, re.I) and \
            find_metric(q) and len(q.split()) <= 8:
        intent = "definition"
    else:
        intent = "lookup"

    if intent in ("numeric", "multi_hop_region", "multi_hop_top") and not periods and not issues:
        issues.append("missing period")
    if intent == "change" and len(periods) < 2:
        issues.append("change questions need two periods")
    return Plan(intent, metric, sites, region, periods, issues)


def tool_calls_for(plan: Plan) -> list[dict]:
    """The (template, params) calls a plan needs. Multi-hop region calls are resolved in two steps by
    the assistant (the region comes from the first call's result)."""
    if plan.issues or not plan.metric:
        return []
    calls = []
    if plan.intent in ("numeric", "change"):
        for per in plan.periods[: 2 if plan.intent == "change" else 1]:
            if plan.sites:
                calls.append({"template": "metric_by_site_period",
                              "params": {"metric": plan.metric, "site_id": plan.sites[0],
                                         "start_date": per.start, "end_date": per.end}})
            else:
                calls.append({"template": "metric_by_region_period",
                              "params": {"metric": plan.metric, "region": plan.region,
                                         "start_date": per.start, "end_date": per.end}})
    elif plan.intent == "multi_hop_region":
        calls.append({"template": "site_lookup", "params": {"site_id": plan.sites[0]}})
    elif plan.intent == "multi_hop_top":
        per = plan.periods[0]
        calls.append({"template": "top_sites_by_metric",
                      "params": {"metric": plan.metric, "start_date": per.start, "end_date": per.end,
                                 "n": 1}})
    return calls
