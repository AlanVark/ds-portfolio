import json

import numpy as np
import pandas as pd
import pytest

from demand_forecast.config import load_config
from demand_forecast.monitoring import collect_alerts, freshness, psi
from demand_forecast.registry import load_model, model_version, save_model


def _state():
    rng = np.random.default_rng(0)
    return {"params": rng.uniform(size=(5, 4)), "level": rng.normal(size=(5, 1)),
            "feature": np.arange(10, dtype=np.int64)}


def test_registry_round_trip_is_pickle_free_and_versioned(tmp_path):
    st = _state()
    v = save_model(tmp_path, "ets", st, {"origin": "2016-01-01"})
    name, back, meta = load_model(tmp_path, "champion")
    assert name == "ets" and meta["origin"] == "2016-01-01"
    for k in st:
        assert np.array_equal(back[k], st[k])
    with np.load(tmp_path / f"{v}.npz", allow_pickle=False) as z:  # plain arrays only
        assert set(z.files) == set(st)
    index = json.loads((tmp_path / "index.json").read_text())
    assert [r["version"] for r in index] == [v]
    assert save_model(tmp_path, "ets", st, {"origin": "2016-01-01"}) == v  # idempotent


def test_version_changes_with_any_parameter_or_metadata():
    st = _state()
    v1 = model_version("ets", st, {"a": 1})
    st2 = {**st, "level": st["level"] + 1e-9}
    assert model_version("ets", st2, {"a": 1}) != v1
    assert model_version("ets", st, {"a": 2}) != v1


def test_registry_rejects_path_like_versions(tmp_path):
    with pytest.raises(ValueError):
        load_model(tmp_path, "../../etc/passwd")


def test_psi_is_zero_for_identical_and_large_for_shifted_inputs():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 5000)
    assert psi(a, a) == pytest.approx(0.0, abs=1e-9)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.05
    assert psi(a, rng.normal(1.0, 1, 5000)) > 0.25


def test_freshness_flags_a_stale_snapshot():
    ok = freshness(pd.Timestamp("2016-01-29"), pd.Timestamp("2016-01-30"), 2)
    stale = freshness(pd.Timestamp("2016-01-29"), pd.Timestamp("2016-02-05"), 2)
    assert ok["ok"] and not stale["ok"] and stale["days_stale"] == 7


def test_alert_budget_keeps_the_most_severe_alerts():
    mon = load_config(CONFIG_PATH).monitoring
    fresh = {"ok": False, "days_stale": 9, "max_staleness_days": 2}
    drift = [{"feature": f"f{i}", "psi": 0.15, "status": "warn"} for i in range(10)]
    out = collect_alerts(fresh, drift, [], mon.max_alerts)
    assert len(out["alerts"]) == mon.max_alerts and out["suppressed"] == 11 - mon.max_alerts
    assert out["alerts"][0]["signal"] == "freshness"
