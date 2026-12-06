import pandas as pd
import pytest

from kpi_diagnostics.cleaning import as_of, clean, local_business_date, naive_daily


@pytest.mark.parametrize("site,ts,expected", [
    ("A", "2026-10-12T03:30:00Z", "2026-10-11"),   # Los Angeles: 20:30 previous local day
    ("A", "2026-10-12T07:00:00Z", "2026-10-12"),   # exactly local midnight belongs to the new day
    ("A", "2026-10-12T06:59:59Z", "2026-10-11"),   # one second before local midnight
    ("B", "2026-11-01T03:59:00Z", "2026-10-31"),   # New York, EDT (UTC-4) before DST ends
    ("B", "2026-11-01T05:30:00Z", "2026-11-01"),   # 01:30 EDT (first occurrence)
    ("B", "2026-11-01T06:30:00Z", "2026-11-01"),   # 01:30 EST (repeated hour after DST ends)
    ("B", "2026-11-02T04:59:00Z", "2026-11-01"),   # 23:59 EST, UTC-5 after the change
    ("C", "2026-11-01T06:59:00Z", "2026-10-31"),   # Phoenix: no DST, always UTC-7
])
def test_local_business_date_timezone_edges(toy_sites, site, ts, expected):
    s = pd.Series(pd.to_datetime([ts], utc=True))
    out = local_business_date(s, pd.Series([site]), toy_sites)
    assert out.iloc[0] == pd.Timestamp(expected)


def test_exact_duplicates_dropped_and_logged(make_facts, toy_sites, make_cfg):
    f = make_facts([{"record_id": "x"}, {"record_id": "y", "route_type": "rural"}])
    f = pd.concat([f, f.iloc[[0]]], ignore_index=True)
    cr = clean(f, toy_sites, make_cfg().data)
    assert cr.flags["duplicates_dropped"] == 1
    assert cr.daily["packages"].sum() == 200
    assert next(e for e in cr.log if e["rule"] == "exact duplicate rows")["rows_affected"] == 1


def test_restatement_latest_version_wins(make_facts, toy_sites, make_cfg):
    f = make_facts([{"record_id": "x", "labor_cost": 90.0, "loaded_at": "2026-10-13T01:00:00Z"},
                    {"record_id": "x", "labor_cost": 100.0, "loaded_at": "2026-10-15T01:00:00Z"}])
    cr = clean(f, toy_sites, make_cfg().data)
    assert cr.daily["labor_cost"].tolist() == [100.0]
    assert cr.flags["restatements_resolved"] == 1


def test_as_of_excludes_late_rows_and_keeps_preliminary_version(make_facts, toy_sites, make_cfg):
    f = make_facts([{"record_id": "x", "labor_cost": 90.0, "loaded_at": "2026-10-13T01:00:00Z"},
                    {"record_id": "x", "labor_cost": 100.0, "loaded_at": "2026-10-15T01:00:00Z"},
                    {"record_id": "late", "loaded_at": "2026-10-16T01:00:00Z"}])
    cfg = make_cfg(data={"snapshot_ts": pd.Timestamp("2026-10-14T00:00:00Z").to_pydatetime()}).data
    cr = clean(f, toy_sites, cfg)
    assert cr.daily["labor_cost"].tolist() == [90.0]
    assert cr.flags["late_rows_excluded"] == 2
    assert len(as_of(f, pd.Timestamp("2026-10-14T00:00:00Z"))) == 1


def test_snapshot_rerun_is_reproducible_after_new_data_arrives(make_facts, toy_sites, make_cfg):
    f = make_facts([{"record_id": "x"}, {"record_id": "y", "route_type": "rural"}])
    cfg = make_cfg(data={"snapshot_ts": pd.Timestamp("2026-10-20T00:00:00Z").to_pydatetime()}).data
    a = clean(f, toy_sites, cfg)
    later = make_facts([{"record_id": "x", "labor_cost": 999.0, "loaded_at": "2026-10-25T00:00:00Z"}])
    b = clean(pd.concat([f, later], ignore_index=True), toy_sites, cfg)
    pd.testing.assert_frame_equal(a.daily, b.daily)
    assert a.snapshot["snapshot_id"] == b.snapshot["snapshot_id"]
    c = clean(pd.concat([f, later], ignore_index=True), toy_sites, make_cfg(data={"snapshot_ts": None}).data)
    assert c.snapshot["snapshot_id"] != a.snapshot["snapshot_id"]


def test_zero_denominator_rows_flagged_and_costs_kept(make_facts, toy_sites, make_cfg):
    f = make_facts([{"record_id": "z", "packages": 0.0, "labor_cost": 0.0, "fuel_cost": 0.0,
                     "other_cost": 0.0, "fleet_cost": 55.0}])
    cr = clean(f, toy_sites, make_cfg().data)
    row = cr.daily.iloc[0]
    assert bool(row["zero_denominator"]) and bool(row["cost_without_volume"])
    assert row["total_cost"] == 55.0
    assert cr.flags["zero_denominator_segment_days"] == 1


def test_missing_and_absent_sites_flagged(make_facts, toy_sites, make_cfg):
    rows = []
    for d in pd.date_range("2026-09-13", "2026-11-07"):
        ts = (d + pd.Timedelta(hours=20)).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows.append({"record_id": f"A{d:%m%d}", "site_id": "A", "event_ts_utc": ts})
        if d < pd.Timestamp("2026-11-01"):     # site B goes dark for the last week
            rows.append({"record_id": f"B{d:%m%d}", "site_id": "B", "event_ts_utc": ts})
    cr = clean(make_facts(rows), toy_sites, make_cfg().data)
    assert cr.flags["excluded_sites"] == ["B", "C", "D"]
    assert cr.flags["absent_sites"] == ["C", "D"]
    assert not cr.daily.loc[cr.daily["site_id"] == "B", "included"].any()
    assert cr.daily.loc[cr.daily["site_id"] == "A", "included"].all()


def test_planted_cleaning_log_counts_match_defects(planted):
    cfg, sim, res = planted
    flags = res["data_quality"]["flags"]
    assert flags["duplicates_dropped"] == len(sim.facts) - len(sim.facts.drop_duplicates())
    assert flags["restatements_resolved"] > 0
    assert flags["utc_date_differs"] > 0           # every night batch closes after midnight UTC
    assert flags["zero_denominator_segment_days"] == cfg.simulation.zero_volume_days
    rules = [e["rule"] for e in res["data_quality"]["cleaning_log"]]
    assert len(rules) == 6


def test_naive_pipeline_uses_utc_dates(planted):
    cfg, sim, _ = planted
    nd = naive_daily(sim.facts, cfg.data)
    utc = sim.facts["event_ts_utc"].dt.tz_localize(None).dt.normalize()
    assert nd["business_date"].max() == utc.max()
