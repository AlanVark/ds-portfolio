"""Scheduled batch job: contract -> clean (as-of snapshot) -> SQL metric layer -> decompositions ->
anomalies -> designs and falsification tests -> evidence JSON, alert payload and report."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .anomaly import detect_reclass, false_alert_rate, injected_recall, score_site_days
from .cleaning import clean, naive_daily
from .config import Config
from .contracts import validate_inputs
from .decompose import (
    arrays_from_segments,
    bridge_variants,
    metric_shapley,
    rate_at_constant_mix,
    rollup,
    segment_drilldown,
    simpson_check,
    total_cost_bridge,
    waterfall,
)
from .evidence import (
    bootstrap,
    did_att,
    evaluate_hypotheses,
    parse_events,
    permutation_p,
    placebo_did,
    regression_check,
    verification_plan,
    volume_scale_test,
)
from .metrics import MetricStore, load_metrics, metric_sql, require_checks, select_metric
from .simulate import simulate_dataset

log = logging.getLogger("kpi_diagnostics")


def _hash_frame(h, df: pd.DataFrame) -> None:
    h.update(pd.util.hash_pandas_object(df.astype(str), index=False).to_numpy().tobytes())


def public_config(cfg: Config) -> dict:
    """Config as JSON with machine-specific paths reduced to file names (the metric hash covers content)."""
    d = cfg.model_dump(mode="json")
    d["data"]["metrics_file"] = Path(d["data"]["metrics_file"]).name
    return d


def run_id_for(facts: pd.DataFrame, sites: pd.DataFrame, events: pd.DataFrame, cfg: Config,
               metric_hash: str) -> str:
    """sha256(data + config + metric definition + package version)[:12]."""
    h = hashlib.sha256()
    for df in (facts, sites, events):
        _hash_frame(h, df)
    h.update(json.dumps(public_config(cfg), sort_keys=True).encode())
    h.update(metric_hash.encode())
    h.update(__version__.encode())
    return h.hexdigest()[:12]


def _metric_change(daily: pd.DataFrame, buckets: list[str]) -> float:
    cols = [f"{b}_cost" for b in buckets]
    out = {}
    for p in ("base", "comparison"):
        d = daily[(daily["period"] == p) & daily["included"]]
        out[p] = d[cols].to_numpy().sum() / d["packages"].sum()
    return float(out["comparison"] - out["base"])


def detector_calibration(cfg: Config) -> dict:
    """False-alert rate of the daily detector on CLEAN synthetic data (no drivers, no anomalies)."""
    sim_cfg = cfg.simulation.model_copy(update={"scenario": "clean",
                                                "n_days": cfg.anomaly.calibration_days})
    c = cfg.model_copy(update={"simulation": sim_cfg,
                               "data": cfg.data.model_copy(update={"snapshot_ts": None})})
    sim = simulate_dataset(c)
    cr = clean(sim.facts, sim.sites, c.data)
    m = select_metric(load_metrics(cfg.data.metrics_file), cfg.data.metric, cfg.data.metric_version)
    st = MetricStore(cr.daily)
    st.compile(m)
    ds = st.daily_site(m)
    sc = score_site_days(ds, cfg.anomaly)
    adj, raw = false_alert_rate(sc), false_alert_rate(sc, "alert_unadjusted", "z_unadjusted")
    naive = false_alert_rate(sc, "alert_seasonal_naive", "z_seasonal_naive")
    rec = detect_reclass(ds, list(m.components), cfg.anomaly)
    power = [injected_recall(ds, cfg.anomaly, lift=x, seed=cfg.simulation.seed) for x in (0.08, 0.12, 0.20)]
    return {"seasonally_adjusted": adj, "seasonal_naive": naive, "unadjusted": raw,
            "budget": cfg.anomaly.false_alert_budget,
            "injected_spike_recall": power,
            "within_budget": bool(adj["rate"] <= cfg.anomaly.false_alert_budget),
            "reclass_false_flags": rec["n_flagged_site_days"]}


def _snapshot_view(facts, sites, cfg: Config, m, buckets) -> dict:
    """Headline numbers at the early snapshot (what an analyst would have seen the morning after)."""
    early = cfg.data.model_copy(update={"snapshot_ts": cfg.data.early_snapshot_ts})
    cr = clean(facts, sites, early)
    st = MetricStore(cr.daily)
    st.compile(m)
    a = arrays_from_segments(st.segment_period(m), buckets)
    sh = metric_shapley(a)
    return {"snapshot": cr.snapshot, "late_rows_excluded": cr.flags["late_rows_excluded"],
            "excluded_sites": cr.flags["excluded_sites"],
            "missing_segment_days": cr.flags["missing_segment_days_in_periods"],
            "total_change": sh["total_change"],
            "mix": sh["factors"]["site_mix"] + sh["factors"]["route_mix"],
            "rate": sum(v for k, v in sh["factors"].items() if k.startswith("rate_"))}


def _recovery(result: dict, truth: dict, tol: float) -> dict:
    """Compare estimates with the synthetic truth: estimand-matched oracle and planted events."""
    o = truth["oracle"]
    b = result["bootstrap"]
    checks = []

    def add(name: str, est: float, true: float, se: float) -> None:
        bound = max(tol, 2 * se) if np.isfinite(se) else tol
        checks.append({"quantity": name, "estimate": est, "truth": true, "error": est - true,
                       "tolerance": bound, "passed": bool(abs(est - true) <= bound)})

    add("total change", b["total_change"]["estimate"], o["total_change"], b["total_change"]["se"])
    add("mix (site + route)", b["mix"]["estimate"], o["mix"], b["mix"]["se"])
    for k in ("rate_labor", "rate_fuel", "rate_fleet", "rate_other"):
        if f"shapley_{k}" in b:
            add(k, b[f"shapley_{k}"]["estimate"], o["shapley"][k], b[f"shapley_{k}"]["se"])
    add("rate at constant mix", b["rate_constant_mix"]["estimate"], o["rate_constant_mix"],
        b["rate_constant_mix"]["se"])
    did_key = next((k for k in b if k.startswith("did_")), None)
    if did_key:
        add("policy ATT on metric (DiD)", b[did_key]["estimate"], truth["policy_att_on_metric"],
            b[did_key]["se"])
    rc = truth["reclass"]
    eps = [e for e in result["reclass"]["episodes"] if e["site_id"] == rc["site"]]
    found = sorted({d for e in eps for d in e["dates"]})
    date_recall = len(set(found) & set(rc["dates"])) / max(len(rc["dates"]), 1)
    amount = sum(e["amount_usd"] for e in eps)
    events = {
        "reclass_site_found": bool(eps),
        "reclass_date_recall": date_recall,
        "reclass_amount_rel_error": ((amount - rc["amount_usd"]) / rc["amount_usd"]
                                     if rc["amount_usd"] else None),
        "reclass_zero_sum": all(e["zero_sum"] for e in eps) if eps else False,
        "other_sites_flagged": sorted({e["site_id"] for e in result["reclass"]["episodes"]} - {rc["site"]}),
        "simpson_reversal_detected": result["simpson"]["reversal"] == o["simpson_reversal"],
        "excluded_sites_match_outage": result["data_quality"]["flags"]["excluded_sites"]
        == ([truth["outage_site"]] if truth.get("outage_site") else []),
    }
    alerts = {(a["site_id"], a["business_date"]) for a in result["anomalies"]["alerts"]}
    spikes = [tuple(x) for x in truth.get("spikes", [])]
    events["spike_recall"] = (sum(s in alerts for s in spikes) / len(spikes)) if spikes else None
    drivers = truth["drivers"]
    shp = b
    mapping = [
        ("mix_shift", drivers["mix_shift"], shp["mix"]["estimate"], "site + route mix"),
        ("fuel_reprice", drivers["fuel_reprice"], shp["shapley_rate_fuel"]["estimate"], "fuel rate"),
        ("site_policy", drivers["site_policy"], shp[did_key]["estimate"] if did_key else float("nan"),
         "DiD ATT"),
        ("labor_efficiency + labor_spikes", drivers["labor_efficiency"] + drivers["labor_spikes"],
         shp["shapley_rate_labor"]["estimate"] - (shp[did_key]["estimate"] if did_key else 0.0),
         "labor rate - DiD ATT"),
        ("reclass + baseline drift", drivers["reclass"] + truth["baseline_drift"],
         shp["shapley_rate_fleet"]["estimate"] + shp["shapley_rate_other"]["estimate"]
         + shp["shapley_zero_volume"]["estimate"], "fleet + other + zero-volume"),
    ]
    driver_rows = [{"driver": d, "planted_contribution": t, "estimate": e, "estimated_by": how,
                    "error": e - t} for d, t, e, how in mapping]
    passed = all(c["passed"] for c in checks) and events["reclass_site_found"] and \
        events["simpson_reversal_detected"] and events["excluded_sites_match_outage"]
    return {"checks": checks, "events": events, "drivers": driver_rows, "passed": bool(passed)}


def run(facts: pd.DataFrame, sites: pd.DataFrame, events: pd.DataFrame, cfg: Config,
        truth: dict | None = None) -> dict:
    """Run the full diagnostic for one snapshot. Returns the evidence dict (JSON-serialisable parts)."""
    contract = validate_inputs(facts, sites, events)
    log.info("contract ok: %d rows, %d sites", contract.n_rows, contract.n_sites_in_facts)
    cr = clean(facts, sites, cfg.data)
    defs = load_metrics(cfg.data.metrics_file)
    m = select_metric(defs, cfg.data.metric, cfg.data.metric_version)
    if not m.components:
        raise ValueError(f"metric {m.name} v{m.version} has no cost components; bucket diagnostics need them")
    buckets = list(m.components)
    store = MetricStore(cr.daily)
    store.compile(m)
    grain, recon = store.grain_check(), store.reconcile(m)
    require_checks(grain, recon)

    seg = store.segment_period(m)
    a = arrays_from_segments(seg, buckets)
    shap = metric_shapley(a)
    bridges = bridge_variants(a)
    drill = segment_drilldown(a)
    simp = simpson_check(a, cfg.diagnostics.simpson_grain)
    other_grain = "site_id" if cfg.diagnostics.simpson_grain == "route_type" else "route_type"
    simp_other = simpson_check(a, other_grain)

    daily_site = store.daily_site(m)
    scored = score_site_days(daily_site, cfg.anomaly)
    c0, c1 = cfg.data.comparison_period
    in_comp = (scored["business_date"] >= pd.Timestamp(c0)) & (scored["business_date"] <= pd.Timestamp(c1))
    alerts = scored[scored["alert"] & in_comp].copy()
    recent_start = pd.Timestamp(c1) - pd.Timedelta(days=cfg.anomaly.recent_days - 1)
    reclass = detect_reclass(daily_site, buckets, cfg.anomaly)

    included = sorted(set(a.site.tolist()))
    evs = parse_events(events, included, cfg)
    design = {e["event_id"]: e["sites"] for e in evs if e["design"]}
    untreated = sorted(set(included) - {s for v in design.values() for s in v})
    did = {}
    for ev_id, tr in design.items():
        did[ev_id] = {"permutation": permutation_p(a, tr), **placebo_did(cr.daily, tr, cfg, buckets)}
        did[ev_id]["placebo"] = {"att_metric": did[ev_id]["att_metric"], "ci": did[ev_id]["ci"]}
    boot = bootstrap(cr.daily, a, cfg, design, untreated)
    for ev_id, tr in design.items():
        did[ev_id]["estimate"] = boot[f"did_{ev_id}"]
        did[ev_id]["att_pct_on_treated"] = did_att(a, tr)["att_pct_on_treated"]
    reg = regression_check(cr.daily, cfg.diagnostics.alpha)
    naive = naive_daily(facts, cfg.data)
    naive_change = _metric_change(naive, buckets)
    vol = volume_scale_test(a, seed=cfg.diagnostics.seed)
    hyps = evaluate_hypotheses(boot, a, evs, did, reclass, reg, naive_change, vol, cfg)

    versions = {}
    for d in [x for x in defs if x.name == m.name and x.components]:
        store.compile(d)
        vs = metric_shapley(arrays_from_segments(store.segment_period(d), list(d.components)))
        versions[d.version] = {"status": d.status, "definition_hash": d.definition_hash(),
                               "total_change": float(vs["total_change"]),
                               **{k: float(v) for k, v in vs["factors"].items()}}
    snap_view = _snapshot_view(facts, sites, cfg, m, buckets) if cfg.data.early_snapshot_ts else None
    calib = detector_calibration(cfg) if cfg.anomaly.calibrate_on_clean_sim else None

    tot = store.total_period(m).set_index("period")
    r0, r1 = float(tot.loc["base", "value"]), float(tot.loc["comparison", "value"])
    tc = boot["total_change"]
    change_pct = r1 / r0 - 1
    flags = cr.flags
    rid = run_id_for(facts, sites, events, cfg, m.definition_hash())
    top = drill.head(cfg.diagnostics.top_n_segments)
    severity = "none"
    if abs(change_pct) >= cfg.alerting.change_threshold_pct and (tc["ci_low"] > 0 or tc["ci_high"] < 0):
        severity = "high" if abs(change_pct) >= 2 * cfg.alerting.change_threshold_pct else "medium"
    recent = alerts[alerts["business_date"] >= recent_start]
    alert = {
        "alert_id": f"{rid}-{m.name}",
        "severity": severity,
        "metric": m.name, "metric_version": m.version, "snapshot_id": cr.snapshot["snapshot_id"],
        "period": {"base": [str(x) for x in cfg.data.base_period],
                   "comparison": [str(x) for x in cfg.data.comparison_period]},
        "value_base": r0, "value_comparison": r1, "change": r1 - r0, "change_pct": change_pct,
        "change_ci": [tc["ci_low"], tc["ci_high"]],
        "top_contributors": [{"factor": k, "usd_per_package": v} for k, v in sorted(
            shap["factors"].items(), key=lambda kv: -abs(kv[1]))[:3]],
        "top_segments": top[["site_id", "route_type", "total_contribution"]].head(5).to_dict("records"),
        "leading_explanation": hyps[0]["hypothesis"] if hyps else None,
        "recent_site_day_anomalies": [{"site_id": r.site_id, "business_date": str(r.business_date.date()),
                                       "z": round(float(r.z), 2)} for r in recent.itertuples()],
        "data_quality": {k: flags[k] for k in ("excluded_sites", "absent_sites", "late_rows_excluded",
                                               "duplicates_dropped", "zero_denominator_segment_days")},
        "causal_claims": [h["id"] for h in hyps if h["label"].startswith("causal")],
        "note": "Contributions are accounting splits unless labelled causal. Verify before acting.",
    }
    result = {
        "run_id": rid,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_version": __version__,
        "config": public_config(cfg),
        "metric": {"name": m.name, "version": m.version, "label": m.label, "numerator": m.numerator,
                   "denominator": m.denominator, "grain": m.grain, "filters": m.filters,
                   "definition_hash": m.definition_hash(), "components": m.components},
        "snapshot": cr.snapshot,
        "periods": {"base": [str(x) for x in cfg.data.base_period],
                    "comparison": [str(x) for x in cfg.data.comparison_period]},
        "contract": contract.as_dict(),
        "data_quality": {"cleaning_log": cr.log, "flags": flags},
        "sql_checks": {"grain": grain, "reconciliation": recon},
        "headline": {"value_base": r0, "value_comparison": r1, "change": r1 - r0, "change_pct": change_pct,
                     "change_ci": [tc["ci_low"], tc["ci_high"]], "packages_base": float(a.n0.sum()),
                     "packages_comparison": float(a.n1.sum())},
        "shapley": shap,
        "bridges": bridges,
        "rate_at_constant_mix": rate_at_constant_mix(a),
        "waterfall": waterfall(a, shap),
        "total_cost_bridge": total_cost_bridge(a, shap),
        "drilldown_top": top.to_dict("records"),
        "rollup_site": rollup(drill, "site_id").to_dict("records"),
        "rollup_route": rollup(drill, "route_type").to_dict("records"),
        "simpson": simp, "simpson_other_grain": simp_other,
        "reclass": reclass,
        "anomalies": {"alerts": [{"site_id": r.site_id, "business_date": str(r.business_date.date()),
                                  "value": float(r.value), "baseline": float(r.baseline), "z": float(r.z)}
                                 for r in alerts.itertuples()],
                      "n_alerts_comparison": int(len(alerts)),
                      "observed_rate": false_alert_rate(scored), "calibration": calib},
        "events": evs, "did": did,
        "regression_check": reg,
        "bootstrap": {k: v for k, v in boot.items() if not k.startswith("_")},
        "n_boot": boot["_n_boot"],
        "naive_change": naive_change,
        "volume_test": vol,
        "hypotheses": hyps,
        "verification_plan": verification_plan(hyps, evs),
        "metric_versions": versions,
        "snapshot_sensitivity": snap_view,
        "alert": alert,
        "sql": metric_sql(m),
    }
    rc = rate_at_constant_mix(a)["usd_per_package"]
    fe = reg["segment_fe"]["pct"]
    result["regression_check"]["agrees_with_decomposition"] = bool(np.sign(fe) == np.sign(rc)
                                                                   and abs(fe - rc / r0) < 0.01)
    if truth and "oracle" in truth:
        result["validation"] = _recovery(result, truth, cfg.diagnostics.recovery_tol)
    result["_frames"] = {"drilldown": drill, "scores": scored, "daily": cr.daily}
    return result


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(str(type(o)))


def write_artifacts(result: dict, out_dir: str | Path) -> Path:
    """Write an immutable run folder (results.json, alert.json, CSVs, report) and update LATEST."""
    from .report import write_report  # local import keeps matplotlib off the API path

    run_dir = Path(out_dir) / result["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    frames = result.pop("_frames")
    frames["drilldown"].to_csv(run_dir / "drilldown.csv", index=False, float_format="%.6f")
    frames["scores"].to_csv(run_dir / "site_day_scores.csv", index=False, float_format="%.6f")
    pd.DataFrame(result["data_quality"]["cleaning_log"]).to_csv(run_dir / "cleaning_log.csv", index=False)
    (run_dir / "metric_views.sql").write_text(";\n\n".join(result["sql"]) + ";\n", encoding="utf-8")
    with open(run_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, default=_jsonable)
    with open(run_dir / "alert.json", "w", encoding="utf-8") as fh:
        json.dump(result["alert"], fh, indent=2, default=_jsonable)
    write_report(result, run_dir, frames)
    (Path(out_dir) / "LATEST").write_text(result["run_id"], encoding="utf-8")
    result["_frames"] = frames
    return run_dir
