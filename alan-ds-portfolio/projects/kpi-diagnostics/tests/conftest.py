from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kpi_diagnostics.config import Config, load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
PROJECT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture
def make_cfg():
    """Factory: default config with a fast bootstrap and optional section overrides."""

    def _make(n_boot: int = 60, calibrate: bool = False, data: dict | None = None,
              anomaly: dict | None = None, **sim) -> Config:
        base = load_config(CONFIG_PATH)
        return base.model_copy(update={
            "diagnostics": base.diagnostics.model_copy(update={"n_boot": n_boot}),
            "anomaly": base.anomaly.model_copy(update={"calibrate_on_clean_sim": calibrate,
                                                       **(anomaly or {})}),
            "data": base.data.model_copy(update=data or {}),
            "simulation": base.simulation.model_copy(update=sim)})

    return _make


_CACHE: dict = {}


@pytest.fixture
def planted(make_cfg):
    """One planted simulation + full pipeline result, shared across tests (computed once)."""
    if "planted" not in _CACHE:
        from kpi_diagnostics.pipeline import run
        from kpi_diagnostics.simulate import simulate_dataset

        cfg = make_cfg()
        sim = simulate_dataset(cfg)
        _CACHE["planted"] = (cfg, sim, run(sim.facts, sim.sites, sim.events, cfg, sim.truth))
    return _CACHE["planted"]


@pytest.fixture
def toy_sites():
    return pd.DataFrame({"site_id": ["A", "B", "C", "D"],
                         "timezone": ["America/Los_Angeles", "America/New_York", "America/Phoenix",
                                      "America/Chicago"]})


@pytest.fixture
def toy_events():
    return pd.DataFrame({"event_id": ["E1"], "event_name": ["x"], "sites": ["A"],
                         "start_date": ["2026-10-11"]})


@pytest.fixture
def make_facts():
    """Builder for raw fact rows: make_facts([{"site_id": "A", "event_ts_utc": "...", ...}, ...])."""

    def _make(rows: list[dict]) -> pd.DataFrame:
        out = []
        for i, r in enumerate(rows):
            base = {"record_id": f"r{i}", "site_id": "A", "route_type": "urban",
                    "event_ts_utc": "2026-10-12T20:00:00Z", "packages": 100.0, "labor_hours": 4.0,
                    "labor_cost": 100.0, "fuel_cost": 20.0, "fleet_cost": 30.0, "other_cost": 10.0}
            base.update(r)
            out.append(base)
        df = pd.DataFrame(out)
        df["event_ts_utc"] = pd.to_datetime(df["event_ts_utc"], utc=True)
        if "loaded_at" in df.columns:
            df["loaded_at"] = pd.to_datetime(df["loaded_at"], utc=True)
        else:
            df["loaded_at"] = df["event_ts_utc"] + pd.Timedelta(hours=5)
        return df

    return _make


@pytest.fixture
def make_daily():
    """Builder for a cleaned grain table from (site, route, date, period, packages, costs...) tuples."""

    def _make(rows: list[tuple]) -> pd.DataFrame:
        df = pd.DataFrame(rows, columns=["site_id", "route_type", "business_date", "period", "packages",
                                         "labor_cost", "fuel_cost", "fleet_cost", "other_cost"])
        df["business_date"] = pd.to_datetime(df["business_date"])
        df["labor_hours"] = df["labor_cost"] / 25.0
        df["total_cost"] = df[["labor_cost", "fuel_cost", "fleet_cost", "other_cost"]].sum(axis=1)
        df["zero_denominator"] = df["packages"] <= 0
        df["included"] = True
        df["n_batches"] = 1
        return df

    return _make


@pytest.fixture
def random_arrays():
    """Random SegmentArrays with a zero-volume segment and a segment present only in one period."""
    from kpi_diagnostics.decompose import SegmentArrays

    def _make(seed: int = 0, n_sites: int = 4, n_routes: int = 3) -> SegmentArrays:
        rng = np.random.default_rng(seed)
        site = np.repeat([f"S{i}" for i in range(n_sites)], n_routes)
        route = np.tile([f"R{j}" for j in range(n_routes)], n_sites)
        k = len(site)
        n0, n1 = rng.uniform(50, 500, k), rng.uniform(50, 500, k)
        c0 = rng.uniform(0.5, 3, (k, 4)) * n0[:, None]
        c1 = rng.uniform(0.5, 3, (k, 4)) * n1[:, None]
        n0[0] = 0.0                  # new segment: exists only in the comparison period
        c0[0] = 0.0
        n1[1] = 0.0                  # zero denominator: cost but no packages in comparison
        c1[1] = [0.0, 0.0, 40.0, 0.0]
        return SegmentArrays(site=site, route=route, buckets=["labor", "fuel", "fleet", "other"],
                             n0=n0, n1=n1, c0=c0, c1=c1)

    return _make
