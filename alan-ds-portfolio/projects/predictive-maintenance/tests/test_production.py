"""Production path: ingestion edge cases, delayed labels, dedup, budget, registry/rollback, monitoring."""
import numpy as np
import pandas as pd
import pytest

from reliability.config import Config, MonitoringConfig
from reliability.monitoring import monitor, psi
from reliability.production import (
    ModelRegistry,
    dedup_alerts,
    inference_id,
    inspection_queue,
    reconcile_labels,
)
from reliability.stream import assign_episodes, ingest, simulate_telemetry

RANGES = Config().ai4i.ranges


def _ev(device="D1", ts=0, arrival=None, unit="K", air=300.0, proc=310.0, rpm=1500.0, torque=40.0,
        wear=10.0, eid=None):
    return {"event_id": eid or f"{device}-{ts}", "device_id": device, "ts": ts,
            "arrival": ts if arrival is None else arrival, "type": "L", "temp_unit": unit,
            "air_temp": air, "process_temp": proc, "rpm": rpm, "torque_nm": torque, "tool_wear_min": wear}


def test_missing_sensor_is_filled_from_the_past_only():
    ev = pd.DataFrame([_ev(ts=0, torque=40.0), _ev(ts=1, torque=np.nan), _ev(ts=2, torque=55.0)])
    out = ingest(ev, RANGES, max_skew=3)
    c = out["clean"].set_index("ts")
    assert c.loc[1, "torque_nm"] == 40.0
    first_missing = pd.DataFrame([_ev(ts=0, torque=np.nan), _ev(ts=1, torque=55.0)])
    q = ingest(first_missing, RANGES, max_skew=3)
    assert len(q["quarantine"]) == 1 and q["quarantine"]["reason"].iloc[0] == "missing_without_history"


def test_unit_conversion_celsius_device():
    ev = pd.DataFrame([_ev(ts=0, unit="C", air=26.85, proc=36.85)])
    c = ingest(ev, RANGES, 3)["clean"]
    assert c["air_temp_k"].iloc[0] == pytest.approx(300.0)
    assert c["process_temp_k"].iloc[0] == pytest.approx(310.0)


def test_out_of_order_late_duplicate_and_range_events():
    ev = pd.DataFrame([_ev(ts=2, arrival=2), _ev(ts=1, arrival=3), _ev(ts=0, arrival=9),
                       _ev(ts=2, arrival=2), _ev(ts=3, rpm=0.0), _ev(ts=5, arrival=4, eid="future")])
    out = ingest(ev, RANGES, max_skew=3)
    log = {e["rule"]: e["rows"] for e in out["log"]}
    assert log["duplicate_event_id"] == 1
    assert log["late_beyond_skew"] == 1          # ts=0 arrived 9 steps late
    assert log["bad_timestamp_or_unit"] == 1     # event time after arrival time
    assert log["range_check"] == 1               # rpm = 0
    assert out["clean"]["ts"].tolist() == [1, 2, 3]
    assert out["clean"].set_index("ts").loc[3, "rpm"] == 1500.0  # glitch replaced by last valid value


def test_delayed_labels_stay_pending_until_the_delay_passes():
    scores = pd.DataFrame({"device_id": ["D1"] * 4, "episode": [0] * 4, "ts": [0, 1, 2, 3], "p": 0.1})
    failures = pd.DataFrame({"device_id": ["D1"], "ts": [3], "episode": [0], "mode": ["osf"]})
    early = reconcile_labels(scores, failures, now=4, label_window=0, label_delay=3)
    assert early["n_resolved"] == 2 and early["pending"] == 2
    assert early["resolved"]["label"].tolist() == [0, 0]
    late = reconcile_labels(scores, failures, now=10, label_window=0, label_delay=3)
    assert late["resolved"]["label"].tolist() == [0, 0, 0, 1]
    wide = reconcile_labels(scores, failures, now=10, label_window=2, label_delay=3)
    assert wide["resolved"]["label"].tolist() == [0, 1, 1, 1]


def test_failures_of_a_later_episode_are_not_attributed_earlier():
    readings = pd.DataFrame({"device_id": ["D1"] * 6, "ts": range(6)})
    failures = pd.DataFrame({"device_id": ["D1"], "ts": [2], "episode": [0], "mode": ["pwf"]})
    ep = assign_episodes(readings, failures)
    assert ep["episode"].tolist() == [0, 0, 0, 1, 1, 1]  # the failing reading belongs to episode 0
    scores = ep.assign(p=0.5)
    lab = reconcile_labels(scores, failures, now=20, label_window=5, label_delay=1)["resolved"]
    assert lab.loc[lab["ts"] >= 3, "label"].sum() == 0


def test_alert_dedup_one_per_device_episode():
    s = pd.DataFrame({"device_id": ["A", "A", "A", "B"], "episode": [0, 0, 1, 0], "ts": [1, 2, 3, 2],
                      "p": [0.6, 0.9, 0.7, 0.8], "alert_raw": [True, True, True, True]})
    alerts, suppressed = dedup_alerts(s)
    assert suppressed == 1 and len(alerts) == 3
    assert alerts[(alerts["device_id"] == "A") & (alerts["episode"] == 0)]["ts"].item() == 1


def test_inspection_queue_honours_the_budget_and_risk_order():
    alerts = pd.DataFrame({"device_id": [f"D{i}" for i in range(6)], "episode": 0, "ts": 0,
                           "p": [0.1, 0.9, 0.5, 0.7, 0.3, 0.2]})
    failures = pd.DataFrame({"device_id": ["D1", "D0"], "ts": [1, 0], "episode": [0, 0], "mode": ["osf"] * 2})
    q = inspection_queue(alerts, failures, budget_per_step=2, n_steps=3, alert_horizon=5)
    insp = q.dropna(subset=["inspected_at"])
    assert insp.groupby("inspected_at").size().max() <= 2
    first = insp[insp["inspected_at"] == 0]["device_id"].tolist()
    assert first == ["D1", "D3"]
    assert q.set_index("device_id").loc["D0", "outcome"] == "expired_failed_in_queue"


def test_inference_ids_are_deterministic_and_unique():
    a = inference_id("gbm-v2", "D1", 5)
    assert a == inference_id("gbm-v2", "D1", 5)
    assert a != inference_id("gbm-v3", "D1", 5) != inference_id("gbm-v2", "D1", 6)


def _payload(v):
    return {"version": v, "base": {"kind": "rule", "wear_limit": 200, "power_band": [3500, 9000]},
            "calibrator": None, "threshold": 0.5, "features": ["tool_wear_min", "power_w"], "metrics": {}}


def test_registry_is_immutable_and_rollback_skips_bad_releases(tmp_path):
    reg = ModelRegistry(tmp_path / "reg")
    for v in ("v1", "v2", "v3"):
        reg.register(_payload(v))
    with pytest.raises(FileExistsError):
        reg.register(_payload("v2"))
    reg.activate("v1")
    reg.activate("v2")
    reg.activate("v3")
    assert reg.rollback("bad canary") == "v2"
    assert reg.rollback("v2 also bad") == "v1"   # walks back instead of bouncing to v3
    assert reg.load().version == "v1"
    with pytest.raises(RuntimeError):
        reg.rollback("nothing left")


def test_psi_detects_shift_and_monitor_recommends_rollback_on_miscalibration():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 5000)) < 0.02
    assert psi(ref, rng.normal(1, 1, 5000)) > 0.25
    p = rng.uniform(0, 0.1, 2000)
    good = pd.DataFrame({"p": p, "label": (rng.random(2000) < p).astype(int)})
    bad = good.assign(p=np.clip(good["p"] * 6, 0, 1))
    empty = pd.DataFrame(columns=["device_id", "episode", "ts", "p"])
    fails = pd.DataFrame(columns=["device_id", "ts", "episode", "mode"])
    cfg = MonitoringConfig(min_resolved=100)
    assert monitor(good, p, 0.01, empty, fails, 5, 100, cfg)["action"] == "none"
    assert monitor(bad, p, 0.01, empty, fails, 5, 100, cfg)["action"] == "rollback"
    drift = monitor(good, p, 0.01, empty, fails, 5, 100, cfg, {"torque_nm": 0.4})
    assert drift["action"] == "retrain_review"


def test_simulator_is_seeded_and_injects_defects():
    cfg = Config().stream.model_copy(update={"n_devices": 20, "n_steps": 40})
    a, b = simulate_telemetry(cfg), simulate_telemetry(cfg)
    pd.testing.assert_frame_equal(a["events"], b["events"])
    ev = a["events"]
    assert ev["event_id"].duplicated().any()
    assert (ev["arrival"] > ev["ts"]).any()
    assert ev[["air_temp", "rpm", "torque_nm"]].isna().any().any()
    assert set(a["failures"]["mode"]) <= {"twf", "hdf", "pwf", "osf", "rnf"}
