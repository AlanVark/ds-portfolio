"""Loaders on tiny committed samples of the real files (formats, headers, units)."""
import pandas as pd
import pytest

from reliability.cleaning import clean_ai4i
from reliability.config import Config
from reliability.contracts import AI4I_REQUIRED, DataContractError, validate_cmapss, validate_rul_truth
from reliability.io import file_sha256, load_ai4i, read_cmapss_table

from .conftest import PROJECT_DIR

FX = PROJECT_DIR / "tests" / "fixtures"


def test_ai4i_sample_loads_with_standard_names_and_kelvin_units():
    df = load_ai4i(FX / "ai4i2020_head200.csv")
    assert list(df.columns) == AI4I_REQUIRED
    assert len(df) == 200 and df["air_temp_k"].between(290, 310).all()
    clean, _ = clean_ai4i(df, Config().ai4i)
    assert (clean["air_temp_c"] < 40).all()


def test_cmapss_sample_parses_26_columns():
    tr = read_cmapss_table(FX / "train_FD001_unit1.txt")
    assert tr.shape == (192, 26) and tr["cycle"].iloc[-1] == 192
    te = read_cmapss_table(FX / "test_FD001_unit1.txt")
    validate_cmapss(te, "test", run_to_failure=False)
    validate_rul_truth(pd.Series([112], index=[1]), te)
    with pytest.raises(DataContractError):
        validate_rul_truth(pd.Series([112, 98]), te)


def test_missing_file_is_a_contract_error(tmp_path):
    with pytest.raises(DataContractError, match="not found"):
        load_ai4i(tmp_path / "nope.csv")
    p = tmp_path / "x.txt"
    p.write_text("abc")
    assert len(file_sha256(p)) == 64
