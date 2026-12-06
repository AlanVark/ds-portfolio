import duckdb
import pytest

from grounded_assistant.benchmark import expected_metric
from grounded_assistant.tools import (
    TEMPLATES,
    QueryTool,
    ToolParameterError,
    ToolPermissionError,
    ToolTimeoutError,
)


def _call(metric="fill_rate", site="DC02", start="2026-05-01", end="2026-05-31"):
    return {"metric": metric, "site_id": site, "start_date": start, "end_date": end}


def test_query_matches_independent_pandas(assets):
    r = assets.tool.run("metric_by_site_period", _call(), "analyst")
    exp = expected_metric(assets.tables, "fill_rate", "2026-05-01", "2026-05-31", site="DC02")
    assert r.rows[0]["value"] == pytest.approx(exp["value"], rel=1e-12)
    assert r.rows[0]["n_days"] == 31


@pytest.mark.parametrize("site", ["DC01'; DROP TABLE daily_site_metrics;--", "DC01 OR 1=1", "dc01", 1, None,
                                  "DC99"])
def test_sql_injection_and_bad_values_are_rejected(assets, site):
    with pytest.raises(ToolParameterError):
        assets.tool.run("metric_by_site_period", _call(site=site))


@pytest.mark.parametrize("params,match", [
    (_call(start="2026-05-31", end="2026-05-01"), "after"),
    (_call(start="2026-02-30", end="2026-03-01"), "calendar"),
    (_call(start="2025-12-01", end="2026-01-31"), "outside"),
    (_call(start="2026-01-01", end="2026-06-30") | {"extra": 1}, "mismatch"),
    ({"metric": "fill_rate", "site_id": "DC01"}, "mismatch"),
    (_call(metric="revenue; DELETE FROM sites"), "allowed"),
    (_call(start="05/01/2026"), "ISO"),
])
def test_strict_parameter_validation(assets, params, match):
    with pytest.raises(ToolParameterError, match=match):
        assets.tool.run("metric_by_site_period", params)


def test_unknown_template_and_free_sql_are_impossible(assets):
    with pytest.raises(ToolParameterError):
        assets.tool.run("SELECT * FROM site_cost_daily", {})
    assert all(t.sql.lstrip().upper().startswith("SELECT") for t in TEMPLATES.values())


def test_span_limit(assets, make_cfg):
    tool = QueryTool(assets.work_dir / "warehouse.duckdb", make_cfg(tools={"max_span_days": 30}).tools)
    with pytest.raises(ToolParameterError, match="span"):
        tool.run("metric_by_site_period", _call(start="2026-01-01", end="2026-03-31"))
    tool.close()


def test_restricted_metric_requires_finance_role(assets):
    with pytest.raises(ToolPermissionError):
        assets.tool.run("metric_by_site_period", _call(metric="cost_per_unit"), "analyst")
    r = assets.tool.run("metric_by_site_period", _call(metric="cost_per_unit"), "finance")
    assert r.rows[0]["value"] > 0


def test_connection_is_read_only(assets):
    con = duckdb.connect(str(assets.work_dir / "warehouse.duckdb"), read_only=True)
    with pytest.raises(duckdb.Error):
        con.execute("DROP TABLE daily_site_metrics")
    with pytest.raises(duckdb.Error):
        con.execute("INSERT INTO sites VALUES ('DC99', 'north', 'x')")
    con.close()
    r = assets.tool.run("site_lookup", {"site_id": "DC03"})
    assert r.rows == [{"site_id": "DC03", "region": "south", "site_type": "regional_dc"}]


def test_row_limit_and_time_limit(assets, make_cfg):
    tool = QueryTool(assets.work_dir / "warehouse.duckdb", make_cfg(tools={"max_rows": 3}).tools)
    r = tool.run("top_sites_by_metric", {"metric": "fill_rate", "start_date": "2026-01-01",
                                         "end_date": "2026-01-31", "n": 8})
    assert len(r.rows) == 3 and r.truncated
    tool.close()
    slow = QueryTool(assets.work_dir / "warehouse.duckdb", make_cfg(tools={"timeout_s": 1e-9}).tools)
    with pytest.raises(ToolTimeoutError):
        slow.run("metric_by_site_period", _call())
    slow.close()
