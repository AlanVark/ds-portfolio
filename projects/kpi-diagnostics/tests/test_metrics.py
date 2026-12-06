import pytest

from kpi_diagnostics.contracts import DataContractError
from kpi_diagnostics.metrics import MetricDef, MetricStore, load_metrics, require_checks, select_metric

from .conftest import PROJECT_DIR

METRICS = PROJECT_DIR / "configs" / "metrics.yml"
GOOD = {"name": "m", "version": "1.0.0", "numerator": "labor_cost", "denominator": "packages",
        "grain": ["site_id", "business_date", "route_type"]}


def test_metric_file_versions_and_active_selection():
    defs = load_metrics(METRICS)
    assert select_metric(defs, "cost_per_package").version == "2.0.0"
    old = select_metric(defs, "cost_per_package", "1.0.0")
    assert old.status == "deprecated" and "other" not in old.components
    with pytest.raises(ValueError, match="no metric"):
        select_metric(defs, "cost_per_package", "9.9.9")


@pytest.mark.parametrize("expr", ["packages; DROP TABLE fact_daily", "secret_col / packages",
                                  "packages' OR '1'='1", "read_csv('x')"])
def test_expressions_outside_whitelist_are_rejected(expr):
    with pytest.raises(ValueError):
        MetricDef(**{**GOOD, "numerator": expr})


def test_bad_filter_and_grain_rejected():
    with pytest.raises(ValueError):
        MetricDef(**{**GOOD, "filters": ["included; select 1"]})
    with pytest.raises(ValueError, match="grain"):
        MetricDef(**{**GOOD, "grain": ["site_id"]})


def test_two_active_versions_rejected(tmp_path):
    p = tmp_path / "m.yml"
    p.write_text("metrics:\n"
                 "  - {name: m, version: '1.0.0', numerator: packages, denominator: labor_hours, "
                 "grain: [site_id, business_date, route_type]}\n"
                 "  - {name: m, version: '1.1.0', numerator: packages, denominator: labor_hours, "
                 "grain: [site_id, business_date, route_type]}\n")
    with pytest.raises(ValueError, match="more than one active"):
        load_metrics(p)


def test_definition_hash_tracks_logic_not_prose():
    a = MetricDef(**GOOD)
    assert MetricDef(**{**GOOD, "description": "reworded"}).definition_hash() == a.definition_hash()
    assert MetricDef(**{**GOOD, "numerator": "fuel_cost"}).definition_hash() != a.definition_hash()


def test_sql_is_ratio_of_sums_not_mean_of_ratios(make_daily):
    daily = make_daily([("A", "urban", "2026-09-13", "base", 1, 10, 0, 0, 0),
                        ("A", "rural", "2026-09-13", "base", 99, 99, 0, 0, 0),
                        ("A", "urban", "2026-10-11", "comparison", 1, 10, 0, 0, 0),
                        ("A", "rural", "2026-10-11", "comparison", 99, 99, 0, 0, 0)])
    m = select_metric(load_metrics(METRICS), "cost_per_package")
    st = MetricStore(daily)
    st.compile(m)
    rec = st.reconcile(m)
    assert rec["passed"]
    base = next(c for c in rec["checks"] if c["period"] == "base")
    assert base["ratio_of_sums"] == pytest.approx(109 / 100)
    assert base["mean_of_segment_ratios"] == pytest.approx((10 + 1) / 2)
    tot = st.total_period(m).set_index("period")
    assert tot.loc["base", "value"] == pytest.approx(1.09)


def test_zero_denominator_gives_null_not_inf(make_daily):
    daily = make_daily([("A", "same_day", "2026-09-13", "base", 0, 0, 0, 50, 0),
                        ("A", "urban", "2026-09-13", "base", 10, 10, 0, 0, 0)])
    m = select_metric(load_metrics(METRICS), "cost_per_package")
    st = MetricStore(daily)
    st.compile(m)
    seg = st.segment_period(m).set_index("route_type")
    assert seg.loc["same_day", "value"] != seg.loc["same_day", "value"]   # NaN (SQL NULL)
    assert st.total_period(m).set_index("period").loc["base", "value"] == pytest.approx(60 / 10)


def test_grain_check_catches_duplicate_keys(make_daily):
    row = ("A", "urban", "2026-09-13", "base", 10, 10, 0, 0, 0)
    st = MetricStore(make_daily([row, row]))
    g = st.grain_check()
    assert not g["passed"] and g["duplicate_keys"] == 1
    with pytest.raises(DataContractError, match="grain"):
        require_checks(g, {"passed": True})
