import numpy as np
import pandas as pd
import pytest

from fleet_opt.data import (
    DataContractError,
    clean_vehicle_types,
    clean_zones,
    read_table,
    sample_network,
    validate_tables,
)


def _rows(logs, rule):
    return next(r["rows"] for r in logs if r["rule"] == rule)


def test_clean_sample_network_has_no_fixes():
    v, z = sample_network()
    cv, vlog = clean_vehicle_types(v)
    cz, zlog = clean_zones(z)
    assert len(cv) == len(v) and len(cz) == len(z)
    assert sum(r["rows"] for r in vlog + zlog) == 0


def test_duplicate_vehicle_type_keeps_first():
    v, _ = sample_network()
    dup = v.iloc[[0]].assign(fixed_cost=999.0)
    cv, log = clean_vehicle_types(pd.concat([v, dup], ignore_index=True))
    assert _rows(log, "duplicate type name") == 1
    assert cv.loc[cv["type"] == "large_van", "fixed_cost"].item() == v.loc[0, "fixed_cost"]


def test_negative_cost_or_zero_capacity_dropped():
    v, _ = sample_network()
    v = v.copy()
    v.loc[1, "capacity"] = 0
    v.loc[2, "cost_per_km"] = -0.1
    cv, log = clean_vehicle_types(v)
    assert _rows(log, "non-positive capacity/speed/range or negative cost") == 2
    assert set(cv["type"]) == {"large_van", "cargo_bike"}


def test_missing_vehicle_value_dropped():
    v, _ = sample_network()
    v = v.astype({"speed_kmh": float})
    v.loc[3, "speed_kmh"] = np.nan
    cv, log = clean_vehicle_types(v)
    assert _rows(log, "missing / non-numeric value") == 1 and "cargo_bike" not in set(cv["type"])


def test_negative_demand_clipped_and_crossed_quantiles_swapped():
    _, z = sample_network()
    z = z.astype({"demand_p50": float, "demand_p90": float})
    z.loc[0, "demand_p50"] = -10.0
    z.loc[1, ["demand_p50", "demand_p90"]] = [900.0, 700.0]
    cz, log = clean_zones(z)
    assert _rows(log, "negative demand quantile") == 1
    assert cz.loc[0, "demand_p50"] == 0
    assert _rows(log, "P90 < P50 (quantiles crossed)") == 1
    assert (cz.loc[1, "demand_p50"], cz.loc[1, "demand_p90"]) == (700.0, 900.0)


def test_inverted_time_window_swapped():
    _, z = sample_network()
    z = z.copy()
    z.loc[2, ["window_start_h", "window_end_h"]] = [19.0, 9.0]
    cz, log = clean_zones(z)
    assert _rows(log, "time window ready > due") == 1
    assert cz.loc[2, "window_start_h"] == 9.0 and cz.loc[2, "window_end_h"] == 19.0


def test_missing_coordinates_and_duplicate_zone_dropped():
    _, z = sample_network()
    extra = pd.DataFrame([["nowhere", None, None, 10, 20, 8, 18, 0, 5, 1.0]], columns=z.columns)
    cz, log = clean_zones(pd.concat([z, z.iloc[[0]], extra], ignore_index=True))
    assert _rows(log, "duplicate zone id") == 1
    assert _rows(log, "missing coordinates or id") == 1
    assert list(cz["zone"]) == list(z["zone"])


def test_dirty_fixture_end_to_end(fixtures_dir):
    cv, vlog = clean_vehicle_types(read_table(fixtures_dir / "vehicles_dirty.csv"))
    cz, zlog = clean_zones(read_table(fixtures_dir / "zones_dirty.csv"))
    assert len(cv) == 4 and len(cz) == 6
    assert sum(r["rows"] for r in vlog) == 3
    assert sum(r["rows"] for r in zlog) == 5
    validate_tables(cv, cz)


def test_missing_column_is_contract_error():
    v, _ = sample_network()
    with pytest.raises(DataContractError, match="missing required columns"):
        clean_vehicle_types(v.drop(columns=["capacity"]))


def test_no_rows_after_cleaning_is_contract_error():
    v, z = sample_network()
    v = v.assign(capacity=0)
    cv, _ = clean_vehicle_types(v)
    with pytest.raises(DataContractError, match="no usable rows"):
        validate_tables(cv, clean_zones(z)[0])
