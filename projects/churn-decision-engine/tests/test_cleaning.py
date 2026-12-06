import numpy as np
import pandas as pd
import pytest

from churn_engine.cleaning import clean_transactions, hash_ids, is_non_product
from churn_engine.config import CleaningConfig, PrivacyConfig
from churn_engine.io import read_transactions

from .conftest import PROJECT_DIR


def _raw(rows):
    cols = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID",
            "Country"]
    return pd.DataFrame(rows, columns=cols)


BASE = [
    ["500001", "22041", "MUG", 6, "2010-01-04 10:00:00", 2.5, 12345.0, "United Kingdom"],
    ["500002", "22042", "CUP", 4, "2010-01-05 10:00:00", 1.5, 12346.0, "EIRE"],
]


def _clean(rows):
    return clean_transactions(_raw(rows), CleaningConfig(), PrivacyConfig())


def _affected(log, rule):
    return int(log.loc[log["rule"] == rule, "rows_affected"].iloc[0])


def test_cancellation_is_moved_to_returns_not_purchases():
    rows = BASE + [["C500003", "22041", "MUG", -2, "2010-01-06 10:00:00", 2.5, 12345.0, "United Kingdom"]]
    pur, ret, log = _clean(rows)
    assert _affected(log, "cancellation") == 1
    assert len(pur) == 2 and len(ret) == 1
    assert ret["value"].iloc[0] == pytest.approx(5.0)


def test_negative_quantity_zero_price_and_extreme_quantity_are_dropped():
    rows = BASE + [["500004", "22043", "X", -3, "2010-01-06 10:00:00", 1.0, 12345.0, "United Kingdom"],
                   ["500005", "22044", "Y", 1, "2010-01-06 10:00:00", 0.0, 12345.0, "United Kingdom"],
                   ["500006", "23843", "Z", 80995, "2010-01-06 10:00:00", 2.08, 12345.0, "United Kingdom"]]
    pur, _, log = _clean(rows)
    assert _affected(log, "non_positive_quantity") == 1
    assert _affected(log, "non_positive_price") == 1
    assert _affected(log, "extreme_quantity") == 1
    assert len(pur) == 2


def test_missing_customer_id_is_excluded_and_counted():
    rows = BASE + [["500007", "22041", "MUG", 1, "2010-01-06 10:00:00", 2.5, np.nan, "United Kingdom"]]
    pur, _, log = _clean(rows)
    assert _affected(log, "missing_customer_id") == 1
    assert pur["customer_key"].notna().all() and len(pur) == 2


def test_exact_duplicates_removed_but_distinct_lines_kept():
    rows = BASE + [BASE[0], ["500001", "22041", "MUG", 7, "2010-01-04 10:00:00", 2.5, 12345.0,
                             "United Kingdom"]]
    pur, _, log = _clean(rows)
    assert _affected(log, "exact_duplicate") == 1
    assert len(pur) == 3


@pytest.mark.parametrize("code", ["POST", "DOT", "M", "C2", "D", "BANK CHARGES", "AMAZONFEE", "ADJUST",
                                  "TEST001", "gift_0001_20", "PADS", "CRUK"])
def test_non_product_codes_are_flagged(code):
    assert bool(is_non_product(pd.Series([code]), CleaningConfig()).iloc[0])


def test_real_products_with_letters_are_kept():
    codes = pd.Series(["85123A", "DCGS0058", "79323P", "22041"])
    assert not is_non_product(codes, CleaningConfig()).any()


def test_country_is_normalised():
    pur, _, log = _clean(BASE)
    assert set(pur["country"]) == {"United Kingdom", "Ireland"}
    assert _affected(log, "country_normalized") == 1


def test_sheet_overlap_detected_and_removed():
    a = ["500001", "22041", "MUG", 6, "2009-12-01 10:00:00", 2.5, 12345.0, "United Kingdom"]
    b = ["500101", "22042", "CUP", 4, "2010-12-02 10:00:00", 1.5, 12346.0, "United Kingdom"]
    c = ["500201", "22043", "JAR", 2, "2010-12-09 10:00:00", 3.0, 12345.0, "United Kingdom"]
    d = ["500301", "22044", "BAG", 1, "2011-01-10 10:00:00", 4.0, 12346.0, "United Kingdom"]
    # sheet 1 = a, b, c; sheet 2 restarts on 2010-12-02 and repeats b, c before new data d
    pur, _, log = _clean([a, b, c, b, c, d])
    row = log.loc[log["rule"] == "sheet_overlap"].iloc[0]
    assert row["rows_affected"] == 2
    assert "2 source blocks" in row["note"] and "identical copies: True" in row["note"]
    assert _affected(log, "exact_duplicate") == 0  # overlap handled before generic de-duplication
    assert len(pur) == 4


def test_ids_are_pseudonymised_deterministically_and_salt_dependent():
    pur, _, _ = _clean(BASE)
    assert not pur.astype(str).apply(lambda c: c.str.contains("12345")).any().any()
    a = hash_ids(pd.Series([12345.0, 12345.0]), "s1")
    b = hash_ids(pd.Series([12345.0]), "s2")
    assert a.iloc[0] == a.iloc[1] and a.iloc[0] != b.iloc[0] and len(a.iloc[0]) == 16


def test_log_is_a_consistent_chain_on_dirty_synthetic_data(sim_raw):
    pur, ret, log = clean_transactions(sim_raw, CleaningConfig(), PrivacyConfig())
    removing = log["action"].isin(["drop", "exclude", "move"])
    assert (log["rows_out"] == log["rows_in"] - np.where(removing, log["rows_affected"], 0)).all()
    assert (log["rows_out"].iloc[:-1].to_numpy() == log["rows_in"].iloc[1:].to_numpy()).all()
    for rule in ("sheet_overlap", "exact_duplicate", "cancellation", "non_product_stockcode",
                 "non_positive_price", "extreme_quantity", "missing_customer_id", "country_normalized"):
        assert _affected(log, rule) > 0, rule
    assert "identical copies: True" in log.loc[log["rule"] == "sheet_overlap", "note"].iloc[0]
    assert (pur["quantity"] > 0).all() and (pur["price"] > 0).all() and len(ret) > 0


def test_real_sample_fixture_is_cleaned_by_every_major_rule():
    """342 rows sampled from UCI Online Retail II (CC BY 4.0), incl. both copies of two overlap invoices."""
    raw = read_transactions(PROJECT_DIR / "tests" / "fixtures" / "online_retail_ii_sample.csv")
    pur, ret, log = clean_transactions(raw, CleaningConfig(), PrivacyConfig())
    for rule in ("sheet_overlap", "cancellation", "non_product_stockcode", "non_positive_price",
                 "extreme_quantity", "missing_customer_id", "country_normalized"):
        assert _affected(log, rule) > 0, rule
    assert not pur["stock_code"].isin(["POST", "DOT", "M", "AMAZONFEE", "BANK CHARGES"]).any()
    assert "EIRE" not in set(pur["country"]) and pur["quantity"].max() <= 10_000
    assert len(ret) > 0 and log["rows_out"].iloc[-1] == len(pur)
