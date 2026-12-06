import numpy as np
import pandas as pd
import pytest

from exptoolkit.data import DataContractError, clean_experiment, data_fingerprint, validate_experiment
from exptoolkit.simulate import simulate_hillstrom_like


def _dirty(cfg):
    df = simulate_hillstrom_like(600, seed=5)
    df = df.astype({"segment": object, "spend": float, "history": float, "visit": float,
                    "conversion": float})
    df.loc[0, "segment"] = "  Mens E-Mail "          # whitespace -> fixed
    df.loc[1, "segment"] = "Kids E-Mail"             # unknown arm -> dropped
    df.loc[2, "visit"] = np.nan                      # missing outcome -> dropped
    df.loc[3, "visit"] = 2                           # invalid binary -> dropped
    df.loc[4, ["visit", "conversion", "spend"]] = [1, 1, -5.0]   # negative spend -> dropped
    df.loc[5, ["visit", "conversion", "spend"]] = [0, 1, 20.0]   # conversion w/o visit -> dropped
    df.loc[6, ["visit", "conversion", "spend"]] = [1, 0, 30.0]   # spend w/o conversion -> dropped
    df.loc[7, "history"] = -1.0                      # negative pre-period covariate -> dropped
    df.loc[8, ["visit", "conversion", "spend"]] = [1, 1, 0.0]    # conversion with zero spend -> flagged
    return df


def test_each_cleaning_rule_is_counted(cfg):
    raw = _dirty(cfg)
    clean, log = clean_experiment(raw, cfg.analysis)
    by = {e["rule"]: e for e in log}
    assert by["arm label whitespace"]["rows"] == 1
    assert by["arm missing or not in config"]["rows"] == 1
    assert by["missing or non-numeric outcome"]["rows"] == 1
    assert by["visit not in {0, 1}"]["rows"] == 1
    assert by["spend negative"]["rows"] == 1
    assert by["conversion without visit"]["rows"] == 1
    assert by["spend > 0 without conversion"]["rows"] == 1
    assert by["history missing or negative"]["rows"] == 1
    zero = by["conversion with zero spend"]
    assert zero["rows"] >= 1 and zero["action"] == "flagged"
    assert len(clean) == len(raw) - 7 == by["output rows"]["rows"]
    assert set(clean["purchase_history"]) <= {"both", "mens_only", "womens_only", "neither"}
    assert (clean["segment"] == "Mens E-Mail").sum() >= 1 and "Kids E-Mail" not in set(clean["segment"])


def test_cleaning_does_not_mutate_input_and_is_deterministic(cfg):
    raw = _dirty(cfg)
    before = data_fingerprint(raw)
    c1, _ = clean_experiment(raw, cfg.analysis)
    c2, _ = clean_experiment(raw, cfg.analysis)
    assert data_fingerprint(raw) == before
    pd.testing.assert_frame_equal(c1, c2)


def test_contract_fails_loudly(cfg):
    raw = simulate_hillstrom_like(900, seed=1)
    with pytest.raises(DataContractError, match="missing required columns"):
        clean_experiment(raw.drop(columns=["spend"]), cfg.analysis)
    only_ctrl = raw.loc[raw["segment"] == "No E-Mail"]
    clean, _ = clean_experiment(only_ctrl, cfg.analysis)
    with pytest.raises(DataContractError, match="fewer than 2 rows"):
        validate_experiment(only_ctrl, clean, cfg.analysis)
    tiny = raw.head(50)
    clean, _ = clean_experiment(tiny, cfg.analysis)
    with pytest.raises(DataContractError, match="min_rows"):
        validate_experiment(tiny, clean, cfg.analysis)


def test_differential_missingness_is_warned(cfg):
    raw = simulate_hillstrom_like(3000, seed=2).astype({"visit": float})
    idx = raw.index[raw["segment"] == "Mens E-Mail"][:100]
    raw.loc[idx, "visit"] = np.nan
    clean, _ = clean_experiment(raw, cfg.analysis)
    rep = validate_experiment(raw, clean, cfg.analysis)
    assert any("differential missingness" in w for w in rep.warnings)
