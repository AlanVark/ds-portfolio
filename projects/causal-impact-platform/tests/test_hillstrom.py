import numpy as np
import pytest

from causal_impact.cli import main
from causal_impact.config import HillstromConfig
from causal_impact.contracts import DataContractError
from causal_impact.crosssection import att_core
from causal_impact.hillstrom import (
    HILLSTROM_COLUMNS,
    clean_hillstrom,
    hillstrom_features,
    hillstrom_validation,
    read_hillstrom,
    rct_benchmark,
    selection_probabilities,
    simulate_hillstrom,
)

from .conftest import CONFIG_PATH, HILLSTROM_FIXTURE

FAST = HillstromConfig(n_boot=39)


def test_fixture_has_the_real_schema_and_is_clean():
    df = read_hillstrom(HILLSTROM_FIXTURE)
    assert list(df.columns) == list(HILLSTROM_COLUMNS)
    out, log = clean_hillstrom(df)
    assert len(out) == len(df)
    assert all(r["rows_dropped"] == 0 for r in log)
    fixed = {r["rule"]: r.get("rows_fixed", 0) for r in log}["zip_code_spelling"]
    assert fixed == int((df.zip_code == "Surburban").sum()) > 0   # real-file spelling is repaired
    assert set(out.zip_code) <= {"Urban", "Suburban", "Rural"}


def test_cleaning_rules_each_count_one_bad_row():
    df = simulate_hillstrom(500, seed=1)
    df.loc[0, "segment"] = "Bogus"
    df.loc[1, "visit"] = 2
    df.loc[2, "recency"] = 13
    df.loc[3, "spend"] = -1.0
    i = int(10 + np.flatnonzero(df.conversion.to_numpy()[10:] == 0)[0])
    df.loc[i, "spend"] = 10.0
    df.loc[5, "history"] = np.nan
    out, log = clean_hillstrom(df)
    counts = {r["rule"]: r["rows_dropped"] for r in log}
    assert counts == {"missing_values": 1, "zip_code_spelling": 0, "invalid_category": 1,
                      "invalid_binary": 1, "recency_out_of_range": 1, "negative_amount": 1,
                      "spend_without_conversion": 1}
    assert len(out) == 494


def test_missing_columns_fail_the_contract():
    with pytest.raises(DataContractError, match="missing required"):
        clean_hillstrom(simulate_hillstrom(100).drop(columns=["channel"]))


def test_features_exclude_outcomes_and_assignment():
    _, names = hillstrom_features(simulate_hillstrom(200))
    assert not set(names) & {"visit", "conversion", "spend", "segment"}


def test_rct_benchmark_recovers_null_and_positive_lifts():
    null = rct_benchmark(simulate_hillstrom(20000, seed=2, visit_lift=0, conversion_lift=0), ["visit"])
    assert null["visit"]["ci_low"] <= 0 <= null["visit"]["ci_high"]
    pos = rct_benchmark(simulate_hillstrom(20000, seed=2), ["visit"])
    assert pos["visit"]["ci_low"] > 0


def test_confounding_biases_naive_and_adjustment_recovers_benchmark():
    res = hillstrom_validation(simulate_hillstrom(30000, seed=4), FAST)
    v = res["outcomes"]["visit"]["estimators"]
    assert v["naive"]["bias"] > 0 and not v["naive"]["bias_ci_covers_zero"]
    assert abs(v["naive"]["bias"]) > 2 * abs(v["aipw"]["bias"])
    assert v["ipw"]["bias_ci_low"] < v["naive"]["bias_ci_low"]
    assert res["selection"]["n_kept"] < res["selection"]["n_full"]


def test_weighting_is_unbiased_across_replications():
    """One sample's bias CI is noisy (per-sample SD of the AIPW bias is about 0.012 at n=30k), so recovery
    is checked on the mean over independent replications, where weighting must remove the naive bias."""
    bias = {m: [] for m in ("naive", "ipw", "aipw")}
    for seed in range(12):
        df, _ = clean_hillstrom(simulate_hillstrom(20000, seed=100 + seed))
        d = (df["segment"] != "No E-Mail").to_numpy(float)
        y = df["visit"].to_numpy(float)
        X, _ = hillstrom_features(df)
        p1, p0 = selection_probabilities(df, 1.0)
        kept = np.random.default_rng(seed).random(len(df)) < np.where(d == 1, p1, p0)
        bench = (p1 * d) @ y / (p1 * d).sum() - (p1 * (1 - d)) @ y / (p1 * (1 - d)).sum()
        r = att_core(X[kept], y[kept], d[kept], (0.0, 1.0))
        for m in bias:
            bias[m].append(r[m] - bench)
    naive = float(np.mean(bias["naive"]))
    assert naive > 0.03
    for m in ("ipw", "aipw"):
        b = np.asarray(bias[m])
        se = b.std(ddof=1) / np.sqrt(b.size)
        assert abs(b.mean()) < max(3 * se, 0.01)
        assert abs(b.mean()) < 0.25 * naive


def test_selection_is_deterministic():
    df = simulate_hillstrom(5000, seed=6)
    a = hillstrom_validation(df, HillstromConfig(n_boot=19))
    b = hillstrom_validation(df, HillstromConfig(n_boot=19))
    assert a["selection"] == b["selection"]
    assert a["outcomes"]["visit"]["estimators"]["aipw"] == b["outcomes"]["visit"]["estimators"]["aipw"]


def test_no_selection_means_naive_is_unbiased():
    res = hillstrom_validation(simulate_hillstrom(20000, seed=8), HillstromConfig(n_boot=39,
                                                                                  selection_strength=0))
    assert res["outcomes"]["visit"]["estimators"]["naive"]["bias_ci_covers_zero"]


def test_cli_hillstrom_on_fixture(tmp_path):
    rc = main(["--config", str(CONFIG_PATH), "hillstrom", "--data", str(HILLSTROM_FIXTURE),
               "--out", str(tmp_path), "--n-boot", "19"])
    assert rc == 0
    runs = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert len(runs) == 1
    for name in ("hillstrom_validation.json", "hillstrom_validation.csv", "hillstrom_validation.png"):
        assert (runs[0] / name).exists()


def test_cli_hillstrom_missing_file_returns_2(tmp_path):
    rc = main(["--config", str(CONFIG_PATH), "hillstrom", "--data", str(tmp_path / "nope.csv")])
    assert rc == 2
