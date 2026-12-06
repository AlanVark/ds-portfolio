"""End-to-end batch job: clean -> validate -> estimate -> diagnose -> decide -> versioned artifacts."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .cleaning import clean_panel, cleaning_summary
from .config import Config
from .contracts import validate_panel
from .crosssection import cross_sectional_estimates
from .decision import recommend, recommend_by_group
from .diagnostics import covariate_balance, placebo_test, pretrend_test, trend_sensitivity
from .estimators import cohort_time_att, naive_pre_post, to_panel, twfe
from .hillstrom import hillstrom_rows, hillstrom_validation
from .sensitivity import evalue_continuous, omitted_confounder_grid

log = logging.getLogger("causal_impact")


def run_id_for(df: pd.DataFrame, cfg: Config, extra: pd.DataFrame | None = None) -> str:
    """sha256(input data + config + package version)[:12]; ``extra`` adds a second dataset."""
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    if extra is not None:
        h.update(pd.util.hash_pandas_object(extra, index=False).to_numpy().tobytes())
    h.update(json.dumps(cfg.model_dump(mode="json"), sort_keys=True).encode())
    h.update(__version__.encode())
    return h.hexdigest()[:12]


def _estimate(df: pd.DataFrame, cfg: Config, n_boot: int | None = None) -> dict:
    d, e = cfg.data, cfg.estimation
    panel = to_panel(df, d.unit, d.time, d.treatment, d.outcome)
    return cohort_time_att(panel, e.control_group, n_boot or e.n_boot, e.seed,
                           e.min_controls_per_cell, e.alpha, e.event_window)


def _row(name: str, estimand: str, est: dict | float, truth: float | None, role: str) -> dict:
    if isinstance(est, dict):
        e, lo, hi = est["estimate"], est.get("ci_low"), est.get("ci_high")
    else:
        e, lo, hi = float(est), None, None
    return {"estimator": name, "estimand": estimand, "role": role, "estimate": float(e),
            "ci_low": lo, "ci_high": hi, "true_value": truth,
            "error": None if truth is None else float(e - truth)}


def comparison_table(comparisons: dict, overall: dict, cs: dict | None) -> list[dict]:
    """One row per estimator, each scored against the truth of ITS OWN estimand (when simulated)."""
    t_did = overall.get("true_value")
    did_estimand = "ATT, all post-adoption weeks"
    rows = [
        _row("Naive pre/post (adopters only)", did_estimand, comparisons["naive_pre_post"], t_did,
             "baseline"),
        _row("Two-way fixed effects (CR1 by station)", did_estimand, comparisons["twfe"], t_did,
             "common default"),
        _row("Cohort-time DiD (bootstrap)", did_estimand, overall, t_did, "primary"),
    ]
    if cs:
        t_cs, t_trim = cs.get("true_value"), cs.get("true_value_trimmed")
        lab = cs["estimand"]
        rows += [
            _row("Naive difference in means (station level)", lab, cs["naive_difference"], t_cs,
                 "baseline"),
            _row("Regression adjustment (OLS, CR1 by station)", lab, cs["regression"], t_cs,
                 "selection on observables"),
            _row("IPW, Hajek (trimmed, bootstrap)", lab + ", trimmed", cs["ipw"], t_trim,
                 "selection on observables"),
            _row("AIPW, doubly robust (trimmed, bootstrap)", lab + ", trimmed", cs["aipw"], t_trim,
                 "selection on observables"),
        ]
    return rows


def run(df: pd.DataFrame, cfg: Config, hillstrom_df: pd.DataFrame | None = None) -> dict:
    """Run the whole analysis on a raw panel. Optionally add the Hillstrom real-data validation."""
    d = cfg.data
    raw_rows = len(df)
    if cfg.cleaning.enabled:
        clean, clog = clean_panel(df, d, cfg.cleaning)
    else:
        clean, clog = df, []
    clean_sum = cleaning_summary(clog, raw_rows, len(clean))
    log.info("cleaning: %s", clean_sum)
    contract = validate_panel(clean, d, cfg.estimation)
    log.info("contract ok: %s", contract.as_dict())

    main = _estimate(clean, cfg)
    balance = covariate_balance(clean, cfg)
    pretrend = pretrend_test(main)
    placebo = placebo_test(clean, cfg)
    sensitivity = trend_sensitivity(main)

    segments = {}
    if d.segment:
        for seg, sub in clean.groupby(d.segment):
            try:
                r = _estimate(sub, cfg, n_boot=min(cfg.estimation.n_boot, 299))
                segments[str(seg)] = r["overall"]
            except ValueError as exc:  # no estimable cells in this segment
                segments[str(seg)] = {"error": str(exc)}

    max_smd = max((abs(b["smd"]) for b in balance), default=0.0)
    warnings = list(contract.warnings)
    if max_smd > cfg.decision.warn_abs_smd:
        warnings.append(
            f"pre-period covariate imbalance (max |SMD| = {max_smd:.2f}); levels are absorbed by station "
            "fixed effects, but consider covariate-conditional DiD if imbalance predicts trends")
    gates = {
        "pretrend": None if pretrend["p_value"] is None
        else pretrend["p_value"] >= cfg.decision.pretrend_p_min,
        "placebo_covers_zero": placebo["covers_zero"],
        "overlap": len([c for c in main["dropped_cells"] if c["t"] is not None]) == 0
        or cfg.estimation.control_group == "not_yet_treated",
    }
    decision = recommend(main["overall"], gates, cfg.decision)

    cs = None
    xs_sens = None
    if cfg.cross_section.enabled:
        cs = cross_sectional_estimates(clean, cfg)
        a = cs["aipw"]
        xs_sens = {
            "target": "AIPW (station level)",
            "evalue": evalue_continuous(a["estimate"], a.get("ci_low", a["estimate"]),
                                        a.get("ci_high", a["estimate"]), cs["sd_y_post_control"]),
            "omitted_confounder": omitted_confounder_grid(
                a["estimate"], cfg.sensitivity.confounder_effects, cfg.sensitivity.confounder_imbalances,
                observed_shift=abs(cs["naive_difference"]["estimate"] - a["estimate"])),
        }
        ov = cs["overlap"]
        trimmed = ov["n_trimmed_treated"] + ov["n_trimmed_control"]
        if trimmed:
            warnings.append(f"propensity trimming removed {trimmed} stations "
                            f"({ov['n_trimmed_treated']} adopters); IPW/AIPW target the trimmed ATT")

    comparisons = {
        "naive_pre_post": naive_pre_post(clean, d.unit, d.time, d.treatment, d.outcome),
        "twfe": twfe(clean, d.unit, d.time, d.treatment, d.outcome),
        "cohort_time_did": main["overall"],
    }
    if cs:
        comparisons.update(naive_difference=cs["naive_difference"], regression=cs["regression"],
                           ipw=cs["ipw"], aipw=cs["aipw"])
    cohorts = {str(r["cohort"]): r for r in main["by_cohort"]}
    hs = None
    if hillstrom_df is not None:
        hs = hillstrom_validation(hillstrom_df, cfg.hillstrom, cfg.estimation.alpha)
    return {
        "run_id": run_id_for(df, cfg, hillstrom_df),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_version": __version__,
        "config": cfg.model_dump(mode="json"),
        "cleaning": {"log": clog, **clean_sum},
        "contract": contract.as_dict(),
        "overall": main["overall"],
        "event_study": main["event_study"],
        "dropped_cells": main["dropped_cells"],
        "comparisons": comparisons,
        "comparison_table": comparison_table(comparisons, main["overall"], cs),
        "cross_section": cs,
        "segments": segments,
        "cohorts": cohorts,
        "group_decisions": {
            "segment": recommend_by_group(segments, gates, cfg.decision),
            "cohort": recommend_by_group(cohorts, gates, cfg.decision),
        },
        "diagnostics": {"balance": balance, "max_abs_smd": max_smd, "pretrend": pretrend,
                        "placebo": placebo, "trend_sensitivity": sensitivity,
                        "cross_section_sensitivity": xs_sens, "gates": gates,
                        "warnings": warnings},
        "decision": decision,
        "hillstrom": hs,
        "_att_gt": main["att_gt"],
    }


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def write_artifacts(result: dict, out_dir: str | Path) -> Path:
    """Write results.json, report.html/.md, charts and CSVs under out_dir/<run_id>/ and update LATEST."""
    from .report import write_report  # local import keeps matplotlib off the API path

    run_dir = Path(out_dir) / result["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    att_gt = result.pop("_att_gt")
    att_gt.to_csv(run_dir / "att_gt.csv", index=False)
    pd.DataFrame(result["comparison_table"]).to_csv(run_dir / "estimator_comparison.csv", index=False)
    pd.DataFrame(result["cleaning"]["log"]).to_csv(run_dir / "cleaning_log.csv", index=False)
    if result.get("cross_section"):
        pd.DataFrame(result["cross_section"]["balance"]).to_csv(run_dir / "balance.csv", index=False)
    if result.get("hillstrom"):
        pd.DataFrame(hillstrom_rows(result["hillstrom"])).to_csv(
            run_dir / "hillstrom_validation.csv", index=False)
    with open(run_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, default=_jsonable)
    write_report(result, run_dir)
    (Path(out_dir) / "LATEST").write_text(result["run_id"], encoding="utf-8")
    result["_att_gt"] = att_gt
    return run_dir
