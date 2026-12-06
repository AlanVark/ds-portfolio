import pandas as pd
import pytest

from grounded_assistant.contracts import DataContractError, validate_tables
from grounded_assistant.corpus import clean_tables
from grounded_assistant.synth import generate_tables, generate_truth_tables


def _rule(log, name):
    return next(e["count"] for e in log if e["rule"] == name)


def test_each_cleaning_rule_counts_the_injected_defects(cfg):
    raw = generate_tables(cfg.synthetic)
    n = len(generate_truth_tables(cfg.synthetic)["daily_site_metrics"])
    k = max(1, round(cfg.synthetic.dirty_row_rate * n))
    clean, log = clean_tables(raw)
    assert _rule(log, "unknown_site_id") == k
    assert _rule(log, "exact_duplicate_row") == k
    assert _rule(log, "negative_or_null_measure") == k
    assert _rule(log, "superseded_load_same_key") == k
    assert _rule(log, "part_exceeds_whole") >= k
    assert len(clean["daily_site_metrics"]) == n


def test_cleaning_recovers_truth_for_shipped_units(cfg):
    truth = generate_truth_tables(cfg.synthetic)["daily_site_metrics"]
    clean, _ = clean_tables(generate_tables(cfg.synthetic))
    a = truth.sort_values(["site_id", "date"])["units_shipped"].to_numpy()
    b = clean["daily_site_metrics"].sort_values(["site_id", "date"])["units_shipped"].to_numpy()
    assert (a == b).all()


def test_contract_passes_on_clean_tables(cfg):
    clean, _ = clean_tables(generate_tables(cfg.synthetic))
    rep = validate_tables(clean)
    assert rep.n_sites == 8 and rep.min_date == "2026-01-01" and rep.max_date == "2026-06-30"


@pytest.mark.parametrize("breakage", ["negative", "duplicate", "part_whole", "missing_col"])
def test_contract_fails_loudly(cfg, breakage):
    clean, _ = clean_tables(generate_tables(cfg.synthetic))
    d = clean["daily_site_metrics"].copy()
    if breakage == "negative":
        d.loc[d.index[0], "labor_hours"] = -1.0
    elif breakage == "duplicate":
        d = pd.concat([d, d.iloc[[0]]], ignore_index=True)
    elif breakage == "part_whole":
        d.loc[d.index[0], "units_on_time"] = d.loc[d.index[0], "units_delivered"] + 1
    else:
        d = d.drop(columns=["picks"])
    with pytest.raises(DataContractError):
        validate_tables({**clean, "daily_site_metrics": d})
