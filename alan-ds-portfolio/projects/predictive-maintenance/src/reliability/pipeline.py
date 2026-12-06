"""End-to-end batch job: clean -> features -> models -> evaluation -> survival -> shadow production run."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .calibration import brier, ece, make_calibrator, reliability_table
from .cleaning import clean_ai4i, clean_cmapss
from .config import AI4I_MODE_COLUMNS, Config
from .contracts import (
    DataContractError,
    assert_no_label_leakage,
    validate_ai4i,
    validate_cmapss,
    validate_rul_truth,
)
from .evaluation import (
    average_precision,
    bootstrap_ci,
    confusion_at,
    cost_optimal_threshold,
    event_level,
    expected_cost,
    phm08_score,
    pr_curve,
    precision_recall_at_k,
    rmse,
    roc_auc,
)
from .features import (
    add_rul,
    ai4i_features,
    ai4i_stratified_split,
    ai4i_time_split,
    cmapss_features,
    last_cycle_rows,
    unit_split,
)
from .models import HistGBM, LogisticIRLS, RidgeRegression, RuleBaseline, mean_life_baseline
from .monitoring import freshness, monitor, psi
from .production import (
    ModelRegistry,
    ScoringModel,
    build_payload,
    dedup_alerts,
    inspection_queue,
    reconcile_labels,
    score_stream,
    stream_features,
)
from .stream import assign_episodes, ingest, simulate_telemetry, window_aggregate
from .survival import (
    concordance_index,
    cox_ph,
    kaplan_meier,
    km_median,
    truncate_to_censor,
    weibull_mle,
)

log = logging.getLogger("reliability")


def run_id_for(data_fingerprint: str, cfg: Config) -> str:
    """sha256(data fingerprint + config + package version)[:12]."""
    h = hashlib.sha256()
    h.update(data_fingerprint.encode())
    h.update(json.dumps(cfg.model_dump(mode="json"), sort_keys=True).encode())
    h.update(__version__.encode())
    return h.hexdigest()[:12]


def fingerprint(data: dict) -> str:
    """Stable fingerprint: file hashes for real data, content hashes for in-memory frames."""
    if data.get("hashes"):
        return json.dumps(data["hashes"], sort_keys=True)
    h = hashlib.sha256()
    for k in ("ai4i", "cm_train", "cm_test"):
        h.update(pd.util.hash_pandas_object(data[k], index=False).to_numpy().tobytes())
    h.update(np.asarray(data["cm_rul"]).tobytes())
    return h.hexdigest()


def _gbm(c, loss: str) -> HistGBM:
    return HistGBM(loss=loss, n_trees=c.gbm_trees, lr=c.gbm_lr, max_depth=c.gbm_depth,
                   min_leaf=c.gbm_min_leaf, l2=c.gbm_l2, n_bins=c.gbm_bins)


def _r(x, nd=4):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), nd)


# ----------------------------------------------------------------------------------------------- AI4I
_PLOT_EDGES = (0.0, 0.002, 0.01, 0.05, 0.2, 0.5, 1.0)


def run_ai4i(raw: pd.DataFrame, cfg: Config) -> dict:
    """Failure-risk classifier: baselines, logistic, GBM, calibration, budget and cost thresholds."""
    a = cfg.ai4i
    contract = validate_ai4i(raw)
    clean, clog = clean_ai4i(raw, a)
    assert_no_label_leakage(a.features, a.forbidden_features, a.label)
    X = ai4i_features(clean, a)
    names = list(X.columns)
    Xv, y = X.to_numpy(float), clean[a.label].to_numpy(int)
    sp = ai4i_time_split(clean, a)
    tr, ca, te = sp["train"], sp["calib"], sp["test"]
    k_budget = max(1, int(round(cfg.costs.alert_budget_frac * len(te))))

    rule = RuleBaseline(a.rule_tool_wear_min, a.rule_power_band_w, names)
    logit = LogisticIRLS(a.logistic_l2).fit(Xv[tr], y[tr])
    gbm = _gbm(a, "logistic").fit(Xv[tr], y[tr])
    raw_scores = {"rule": lambda Z: rule.score(Z) / 2.3, "logistic": logit.predict_proba,
                  "gbm": gbm.predict_proba}

    models, calibrators, test_p = {}, {}, {}
    for name, f in raw_scores.items():
        s_ca, s_te = f(Xv[ca]), f(Xv[te])
        entry = {"pr_auc": bootstrap_ci(average_precision, [s_te, y[te]], cfg.n_boot, cfg.seed),
                 "roc_auc": _r(roc_auc(s_te, y[te]))}
        prec, rec = precision_recall_at_k(s_te, y[te], k_budget)
        entry["precision_at_k"] = bootstrap_ci(
            lambda s, yy: precision_recall_at_k(s, yy, k_budget)[0], [s_te, y[te]], cfg.n_boot, cfg.seed)
        entry["recall_at_k"] = _r(rec)
        cal_metrics = {}
        for kind in ("platt", "isotonic"):
            cal = make_calibrator(kind).fit(s_ca, y[ca])
            pc = cal.transform(s_te)
            cal_metrics[kind] = {"brier": _r(brier(pc, y[te]), 5),
                                 "ece": _r(ece(pc, y[te], a.n_calib_bins), 5)}
            calibrators[(name, kind)] = cal
            if kind == a.calibration:
                test_p[name] = pc
        if name != "rule":
            cal_metrics["uncalibrated"] = {"brier": _r(brier(s_te, y[te]), 5),
                                           "ece": _r(ece(s_te, y[te], a.n_calib_bins), 5)}
        entry["calibration"] = cal_metrics
        models[name] = entry

    # Cost-sensitive threshold chosen on the calibration block (calibrated p), evaluated on test.
    c = cfg.costs
    decision = {}
    for name in ("logistic", "gbm"):
        cal = calibrators[(name, a.calibration)]
        p_ca = cal.transform(raw_scores[name](Xv[ca]))
        thr = cost_optimal_threshold(p_ca, y[ca], c.missed_failure, c.inspection)
        p_te = test_p[name]
        conf = confusion_at(p_te, y[te], thr["threshold"])
        decision[name] = {**thr, "test": conf,
                          "test_cost": expected_cost(p_te >= thr["threshold"], y[te], c.missed_failure,
                                                     c.inspection),
                          "test_cost_bayes": expected_cost(p_te >= thr["bayes_threshold"], y[te],
                                                           c.missed_failure, c.inspection)}
    rf = rule.flags(Xv[te])
    decision["rule_flags"] = {"test": confusion_at(rf.astype(float), y[te], 0.5),
                              "test_cost": expected_cost(rf, y[te], c.missed_failure, c.inspection)}
    topk = np.zeros(len(te), bool)
    topk[np.argsort(-test_p["gbm"], kind="stable")[:k_budget]] = True
    policies = {
        "inspect_none": expected_cost(np.zeros(len(te), bool), y[te], c.missed_failure, c.inspection),
        "rule_flags": decision["rule_flags"]["test_cost"],
        "gbm_top_k_budget": expected_cost(topk, y[te], c.missed_failure, c.inspection),
        "gbm_cost_threshold": decision["gbm"]["test_cost"],
        "logistic_cost_threshold": decision["logistic"]["test_cost"],
    }

    # Segments (product type) for the deployed model.
    seg = []
    p_gbm = test_p["gbm"]
    types = clean["type"].to_numpy()[te]
    for t in ("L", "M", "H"):
        m = types == t
        yy, pp = y[te][m], p_gbm[m]
        kk = max(1, int(round(c.alert_budget_frac * m.sum())))
        seg.append({"type": t, "n": int(m.sum()), "failures": int(yy.sum()),
                    "failure_rate": _r(yy.mean()), "mean_p": _r(pp.mean()),
                    "pr_auc": _r(average_precision(pp, yy)) if yy.sum() else None,
                    "precision_at_k": _r(precision_recall_at_k(pp, yy, kk)[0]) if yy.sum() else None,
                    "k": kk, "brier": _r(brier(pp, yy), 5),
                    "recall_at_cost_threshold":
                        _r(confusion_at(pp, yy, decision["gbm"]["threshold"])["recall"])
                    if yy.sum() else None})

    # Failure-mode analysis (modes used for evaluation only).
    modes_te = clean.iloc[te][list(AI4I_MODE_COLUMNS)].to_numpy()
    thr = decision["gbm"]["threshold"]
    fm = []
    for j, mname in enumerate([*AI4I_MODE_COLUMNS, "no_mode_flag"]):
        if mname == "no_mode_flag":
            m = (y[te] == 1) & (modes_te.sum(1) == 0)
        else:
            m = (modes_te[:, j] == 1) & (y[te] == 1)
        fm.append({"mode": mname.upper() if mname != "no_mode_flag" else mname, "test_failures": int(m.sum()),
                   "caught_at_threshold": int(np.sum(m & (p_gbm >= thr))),
                   "caught_in_top_k": int(np.sum(m & topk)),
                   "mean_p": _r(p_gbm[m].mean()) if m.any() else None})

    # Sensitivity: a stratified random split (ignores time order).
    ss = ai4i_stratified_split(y, (a.train_frac, a.calib_frac), cfg.seed)
    g2 = _gbm(a, "logistic").fit(Xv[ss["train"]], y[ss["train"]])
    strat_ap = average_precision(g2.predict_proba(Xv[ss["test"]]), y[ss["test"]])

    pc, rc, _ = pr_curve(p_gbm, y[te])
    pr_rule = pr_curve(raw_scores["rule"](Xv[te]), y[te])
    pr_log = pr_curve(test_p["logistic"], y[te])
    gbm_payload_cal = calibrators[("gbm", a.calibration)].to_dict()
    rule_cal = calibrators[("rule", "isotonic")]
    p_rule_ca = rule_cal.transform(raw_scores["rule"](Xv[ca]))
    rule_thr = cost_optimal_threshold(p_rule_ca, y[ca], c.missed_failure, c.inspection)["threshold"]
    return {
        "contract": contract, "cleaning_log": clog,
        "split": {k: {"rows": int(len(v)), "failures": int(y[v].sum()), "failure_rate": _r(y[v].mean()),
                      "udi_range": [int(clean["udi"].iloc[v].min()), int(clean["udi"].iloc[v].max())]}
                  for k, v in sp.items()},
        "features": names, "alert_budget_k": k_budget, "models": models, "decision": decision,
        "policy_costs_test": policies, "segments": seg, "failure_modes": fm,
        "stratified_split_gbm_pr_auc": _r(strat_ap),
        "logistic_coef": dict(zip(names, np.round(logit.original_scale_coef()[1], 6).tolist(), strict=True)),
        "gbm_split_counts": dict(zip(names, gbm.feature_gain_counts(len(names)).astype(int).tolist(),
                                     strict=True)),
        "reliability": {name: reliability_table(test_p[name], y[te], a.n_calib_bins) for name in ("logistic",
                                                                                               "gbm")},
        "reliability_uncal_gbm": reliability_table(gbm.predict_proba(Xv[te]), y[te], a.n_calib_bins),
        "reliability_plot": {
            "raw": reliability_table(gbm.predict_proba(Xv[te]), y[te], edges=_PLOT_EDGES),
            "calibrated": reliability_table(p_gbm, y[te], edges=_PLOT_EDGES)},
        "precision_at_k_diff_gbm_minus_rule": bootstrap_ci(
            lambda s1, s2, yy: (precision_recall_at_k(s1, yy, k_budget)[0]
                                - precision_recall_at_k(s2, yy, k_budget)[0]),
            [p_gbm, raw_scores["rule"](Xv[te]), y[te]], cfg.n_boot, cfg.seed),
        "_pr": {"gbm": (pc, rc), "rule": pr_rule[:2], "logistic": pr_log[:2]},
        "_test_p": p_gbm, "_test_y": y[te],
        "_payloads": {
            "rule-v1": build_payload("rule-v1", {"kind": "rule", "wear_limit": a.rule_tool_wear_min,
                                                 "power_band": list(a.rule_power_band_w)},
                                     rule_cal.to_dict(), rule_thr, names,
                                     {"pr_auc": models["rule"]["pr_auc"]}),
            "gbm-v2": build_payload("gbm-v2", gbm.to_dict(), gbm_payload_cal, decision["gbm"]["threshold"],
                                    names, {"pr_auc": models["gbm"]["pr_auc"]}),
        },
        "_ref_features": X.iloc[tr],
        "_ref_raw": clean.iloc[tr][["air_temp_k", "process_temp_k", "rpm", "torque_nm"]],
        "_ref_ece": ece(p_gbm, y[te], a.n_calib_bins),
    }


# -------------------------------------------------------------------------------------------- C-MAPSS
def run_cmapss(train_raw: pd.DataFrame, test_raw: pd.DataFrame, rul_true: pd.Series, cfg: Config) -> dict:
    """RUL regression with an engine-grouped split, official test scoring and event-level alerting."""
    c = cfg.cmapss
    contracts = {"train": validate_cmapss(train_raw, "cmapss_train", True),
                 "test": validate_cmapss(test_raw, "cmapss_test", False)}
    validate_rul_truth(rul_true, test_raw)
    cl = clean_cmapss(train_raw, test_raw, c)
    tr = add_rul(cl["train"], c.rul_cap)
    sensors = cl["sensors"]
    F_tr = cmapss_features(tr, sensors, c)
    F_tr = F_tr.join(tr[["rul", "rul_raw"]])
    F_te = cmapss_features(cl["test"], sensors, c)
    feat_cols = [k for k in F_tr.columns if k not in ("unit", "rul", "rul_raw")]
    if (F_tr["rul_raw"] < 0).any():
        raise DataContractError("post-failure rows found in training data")

    tr_units, va_units = unit_split(F_tr["unit"].to_numpy(), c.val_frac, cfg.seed)
    if set(tr_units) & set(va_units):
        raise DataContractError("engine appears in both train and validation")
    mtr = F_tr["unit"].isin(tr_units).to_numpy()
    lives_tr = tr[tr["unit"].isin(tr_units)].groupby("unit")["cycle"].max().to_numpy()
    Xa, ya = F_tr[feat_cols].to_numpy(float), F_tr["rul"].to_numpy(float)
    preds_val = {
        "mean_life_baseline": mean_life_baseline(lives_tr, F_tr.loc[~mtr, "cycle"], c.rul_cap),
        "ridge": np.clip(RidgeRegression(c.ridge_alpha).fit(Xa[mtr], ya[mtr]).predict(Xa[~mtr]), 0,
                         c.rul_cap),
        "gbm": np.clip(_gbm(c, "squared").fit(Xa[mtr], ya[mtr]).predict(Xa[~mtr]), 0, c.rul_cap),
    }
    va = F_tr.loc[~mtr, ["unit", "cycle", "rul", "rul_raw"]].reset_index(drop=True)
    validation, events, per_engine = {}, {}, None
    for name, pv in preds_val.items():
        validation[name] = {"rmse_capped_all_cycles": _r(rmse(pv, va["rul"]), 3)}
        ev = event_level(va.assign(pred=pv), c.alert_rul, c.lead_time, c.false_alarm_rul)
        if name == "gbm":
            per_engine = ev["per_engine"]
        events[name] = {k: v for k, v in ev.items() if k != "per_engine"}

    # Refit on all training engines; score the last observed cycle of each official test engine.
    lives_all = tr.groupby("unit")["cycle"].max().to_numpy()
    last = last_cycle_rows(F_te)
    Xt = last[feat_cols].to_numpy(float)
    truth = rul_true.reindex(last["unit"].to_numpy()).to_numpy(float)
    gbm_all = _gbm(c, "squared").fit(Xa, ya)
    test_pred = {
        "mean_life_baseline": mean_life_baseline(lives_all, last["cycle"], c.rul_cap),
        "ridge": np.clip(RidgeRegression(c.ridge_alpha).fit(Xa, ya).predict(Xt), 0, c.rul_cap),
        "gbm": np.clip(gbm_all.predict(Xt), 0, c.rul_cap),
    }
    test_metrics = {}
    units = last["unit"].to_numpy()
    for name, pt in test_pred.items():
        test_metrics[name] = {
            "rmse": bootstrap_ci(rmse, [pt, truth], cfg.n_boot, cfg.seed),
            "rmse_vs_capped_truth": _r(rmse(pt, np.minimum(truth, c.rul_cap)), 3),
            "phm08_score": _r(phm08_score(pt, truth), 1),
            "mean_error": _r(float(np.mean(pt - truth)), 3),
        }
    test_df = pd.DataFrame({"unit": units, "last_cycle": last["cycle"].to_numpy(), "rul_true": truth,
                            **{f"pred_{k}": np.round(v, 2) for k, v in test_pred.items()}})
    return {"contracts": contracts, "cleaning_log": cl["log"], "sensors_kept": sensors,
            "sensors_dropped": cl["dropped"], "n_features": len(feat_cols),
            "split": {"train_engines": int(len(tr_units)), "validation_engines": int(len(va_units)),
                      "overlap": int(len(set(tr_units) & set(va_units)))},
            "validation": validation, "event_level": events, "test": test_metrics,
            "_test_df": test_df, "_per_engine": per_engine, "_clean_train": cl["train"],
            "_val_frame": va.assign(pred=preds_val["gbm"])}


# ------------------------------------------------------------------------------------------- Survival
_COX_KEYS = ("beta", "se", "hazard_ratio", "hazard_ratio_per_sd", "z", "lr_stat", "loglik", "events")


def run_survival(clean_train: pd.DataFrame, cfg: Config) -> dict:
    """KM, Weibull and Cox on engine lifetimes; a truncated (censored) copy demonstrates censoring."""
    s = cfg.survival
    life = clean_train.groupby("unit")["cycle"].max()
    t_full, e_full = life.to_numpy(float), np.ones(len(life), int)
    t_c, e_c = truncate_to_censor(t_full, s.censor_frac, cfg.seed)
    covs = [v for v in s.cox_covariates if v in clean_train.columns]
    base = clean_train[clean_train["cycle"] <= s.baseline_cycles].groupby("unit")[covs].mean().loc[life.index]
    Xb = base.to_numpy(float)
    km_f, km_c = kaplan_meier(t_full, e_full), kaplan_meier(t_c, e_c)
    out = {"n_engines": int(len(life)), "censored_engines": int((e_c == 0).sum()),
           "mean_life_observed": _r(t_full.mean(), 2),
           "km_median_full": km_median(km_f), "km_median_censored": km_median(km_c),
           "naive_median_censored_as_failures": float(np.median(t_c)),
           "naive_median_drop_censored": float(np.median(t_c[e_c == 1])),
           "weibull_full": weibull_mle(t_full, e_full), "weibull_censored": weibull_mle(t_c, e_c),
           "cox_covariates": covs}
    if covs:
        cf = cox_ph(t_full, e_full, Xb, s.cox_l2)
        cc = cox_ph(t_c, e_c, Xb, s.cox_l2)
        risk = Xb @ np.asarray(cf["beta"])
        out["cox_full"] = {k: cf[k] for k in _COX_KEYS}
        out["cox_censored"] = {k: cc[k] for k in _COX_KEYS}
        out["cox_concordance_in_sample"] = _r(concordance_index(t_full, e_full, risk))
    out["_km"] = {"full": km_f, "censored": km_c, "naive": kaplan_meier(t_c, np.ones(len(t_c), int))}
    return out


# ----------------------------------------------------------------------------------------- Production
def _shadow_window(agg, model, cfg: Config, failures, now: int):
    """Score -> dedup alerts -> reconcile delayed labels, for one block of aggregated readings."""
    st = cfg.stream
    scores = score_stream(agg, model, cfg.ai4i)
    alerts, suppressed = dedup_alerts(scores)
    rec = reconcile_labels(scores, failures, now, st.label_window, st.label_delay)
    return scores, alerts, suppressed, rec


def run_production(ai: dict, cfg: Config, registry_dir: Path | None) -> dict:
    """Shadow-mode production simulation on synthetic telemetry using the registered models.

    Steps: ingest + validate -> episodes from the maintenance log -> windowed aggregation -> score with
    the ACTIVE registry model (inference ids) -> dedup alerts -> budgeted inspection queue -> delayed
    label reconciliation -> monitoring before/after an injected torque drift. Finally a deliberately
    broken release (serving feature order differs from training order, a classic train/serve skew bug)
    is canaried on the last quarter of steps, monitored and rolled back.
    """
    st, a = cfg.stream, cfg.ai4i
    sim = simulate_telemetry(st, ai.get("_ref_raw"))
    ing = ingest(sim["events"], a.ranges, st.max_clock_skew)
    readings = assign_episodes(ing["clean"], sim["failures"])
    agg = window_aggregate(readings, st.window)
    if st.score_every > 1:
        agg = agg[agg["ts"] % st.score_every == 0]
    reg = ModelRegistry(registry_dir) if registry_dir is not None else None
    if reg is not None:
        for v in ("rule-v1", "gbm-v2"):
            if v not in reg.versions():
                reg.register(ai["_payloads"][v])
        reg.activate("rule-v1", "initial baseline")
        reg.activate("gbm-v2", "offline gates passed (PR-AUC, calibration)")
    model = reg.load() if reg else ScoringModel(ai["_payloads"]["gbm-v2"])
    now = st.n_steps - 1
    scores, alerts, suppressed, rec = _shadow_window(agg, model, cfg, sim["failures"], now)
    queue = inspection_queue(alerts, sim["failures"], st.budget_per_step, st.n_steps, st.alert_horizon)
    res = rec["resolved"]
    feats = stream_features(agg, a)
    ref = ai["_ref_features"]
    split_ts = st.drift_step if st.drift_step is not None else st.n_steps // 2
    insp = queue[queue["inspected_at"].notna()] if len(queue) else queue
    util = float(len(insp) / (st.budget_per_step * st.n_steps))
    phases = {}
    for phase in ("before_drift", "after_drift"):
        after = phase == "after_drift"
        m_s = (res["ts"] >= split_ts) == after
        m_a = (alerts["ts"] >= split_ts) == after
        m_f = ((agg["ts"] >= split_ts) == after).to_numpy()
        fd = {f: psi(ref[f], feats.loc[m_f, f]) for f in ("torque_nm", "tool_wear_min", "rpm")}
        r = monitor(res[m_s], ai["_test_p"], ai["_ref_ece"], alerts[m_a], sim["failures"],
                    st.alert_horizon, now, cfg.monitoring, fd, util)
        sub = res[m_s]
        r["pr_auc"] = _r(average_precision(sub["p"], sub["label"])) if sub["label"].sum() else None
        phases[phase] = r

    # Canary of a misconfigured release on the last 25% of steps, then the rollback procedure.
    canary = None
    if reg is not None:
        good = ai["_payloads"]["gbm-v2"]
        bad = dict(good, version="gbm-v3-feature-skew", features=good["features"][1:] + good["features"][:1])
        if bad["version"] not in reg.versions():
            reg.register(bad)
        reg.activate(bad["version"], "release candidate")
        tail = agg[agg["ts"] >= int(st.n_steps * 0.75)]
        c_scores, c_alerts, _, c_rec = _shadow_window(tail, reg.load(), cfg, sim["failures"], now)
        c_fd = {"torque_nm": psi(ref["torque_nm"], stream_features(tail, a)["torque_nm"])}
        c_mon = monitor(c_rec["resolved"], ai["_test_p"], ai["_ref_ece"], c_alerts, sim["failures"],
                        st.alert_horizon, now, cfg.monitoring, c_fd)
        rolled = reg.rollback(f"canary monitoring action = {c_mon['action']}") \
            if c_mon["action"] == "rollback" else None
        c_res = c_rec["resolved"]
        canary = {"version": bad["version"], "bug": "serving feature order rotated by one column",
                  "alerts": int(len(c_alerts)), "ece": c_mon["checks"]["calibration_ece"]["value"],
                  "false_alarm_rate": c_mon["checks"]["false_alarm_rate"]["value"],
                  "pr_auc": (_r(average_precision(c_res["p"], c_res["label"]))
                             if c_res["label"].sum() else None),
                  "action": c_mon["action"], "rolled_back_to": rolled, "active_after": reg.active()}
    outcomes = queue["outcome"].value_counts().to_dict() if len(queue) else {}
    per_step = queue.dropna(subset=["inspected_at"]).groupby("inspected_at").size() if len(queue) else None
    useful = queue[queue["outcome"] == "inspected_before_failure"] if len(queue) else queue
    return {
        "devices": st.n_devices, "steps": st.n_steps, "raw_events": int(len(sim["events"])),
        "true_failures": int(len(sim["failures"])),
        "failure_modes": sim["failures"]["mode"].value_counts().to_dict(),
        "ingestion_log": ing["log"], "quarantined": int(len(ing["quarantine"])), "scores": int(len(scores)),
        "alerts_raw": int(scores["alert_raw"].sum()), "alerts_deduplicated": int(len(alerts)),
        "alerts_suppressed": suppressed, "queue_outcomes": {k: int(v) for k, v in outcomes.items()},
        "inspection_precision": _r(len(useful) / max(len(insp), 1)),
        "median_inspection_lead_steps": _r(useful["lead_steps"].median()) if len(useful) else None,
        "max_inspections_per_step": int(per_step.max()) if per_step is not None and len(per_step) else 0,
        "budget_per_step": st.budget_per_step, "budget_utilisation": _r(util),
        "failures_per_step": _r(len(sim["failures"]) / st.n_steps, 2),
        "labels_resolved": rec["n_resolved"], "labels_pending": rec["pending"],
        "stream_pr_auc_resolved": (_r(average_precision(res["p"], res["label"]))
                                   if res["label"].sum() else None),
        "monitoring": phases, "canary": canary,
        "active_model_after": reg.active() if reg else model.version,
        "freshness": freshness(readings, now, st.max_clock_skew + 1),
        "_scores": scores, "_queue": queue,
    }


# ------------------------------------------------------------------------------------------------ run
def run(data: dict, cfg: Config, out_dir: str | Path | None = None) -> dict:
    """Run every stage. `data` = {"ai4i", "cm_train", "cm_test", "cm_rul", optional "hashes", "source"}.

    With `out_dir`, the shadow-mode model registry lives in <out_dir>/<run_id>/registry.
    """
    fp = fingerprint(data)
    rid = run_id_for(fp, cfg)
    registry_dir = Path(out_dir) / rid / "registry" if out_dir else None
    log.info("run %s: AI4I classifier", rid)
    ai = run_ai4i(data["ai4i"], cfg)
    log.info("run %s: C-MAPSS RUL", rid)
    cm = run_cmapss(data["cm_train"], data["cm_test"], data["cm_rul"], cfg)
    log.info("run %s: survival", rid)
    sv = run_survival(cm["_clean_train"], cfg)
    log.info("run %s: shadow production simulation", rid)
    prod = run_production(ai, cfg, registry_dir)
    return {"run_id": rid, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "package_version": __version__, "data_source": data.get("source", "synthetic"),
            "data_hashes": data.get("hashes"), "config": cfg.model_dump(mode="json"),
            "ai4i": ai, "cmapss": cm, "survival": sv, "production": prod}


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(str(o)[:80])


def public_view(result: dict) -> dict:
    """Drop private (underscore) keys recursively one level down, for results.json."""
    out = {}
    for k, v in result.items():
        if k.startswith("_"):
            continue
        out[k] = {kk: vv for kk, vv in v.items() if not kk.startswith("_")} if isinstance(v, dict) else v
    return out


def write_artifacts(result: dict, out_dir: str | Path) -> Path:
    """Write results.json, CSVs, charts and the report into an immutable run folder; update LATEST."""
    from .report import write_report  # keeps matplotlib off the API path

    run_dir = Path(out_dir) / result["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    ai, cm, sv, pr = result["ai4i"], result["cmapss"], result["survival"], result["production"]
    pd.DataFrame(ai["cleaning_log"] + cm["cleaning_log"]).to_csv(run_dir / "cleaning_log.csv", index=False)
    pd.DataFrame(pr["ingestion_log"]).to_csv(run_dir / "stream_ingestion_log.csv", index=False)
    pd.DataFrame(ai["segments"]).to_csv(run_dir / "ai4i_segments.csv", index=False)
    pd.DataFrame(ai["failure_modes"]).to_csv(run_dir / "ai4i_failure_modes.csv", index=False)
    cm["_test_df"].to_csv(run_dir / "cmapss_test_predictions.csv", index=False)
    cm["_per_engine"].to_csv(run_dir / "cmapss_validation_lead_times.csv", index=False)
    sv["_km"]["full"].to_csv(run_dir / "km_full.csv", index=False)
    sv["_km"]["censored"].to_csv(run_dir / "km_censored.csv", index=False)
    pr["_scores"].head(500).to_csv(run_dir / "inference_log_sample.csv", index=False)
    pr["_queue"].head(500).to_csv(run_dir / "inspection_queue_sample.csv", index=False)
    with open(run_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(public_view(result), fh, indent=2, default=_jsonable)
    write_report(result, run_dir)
    (Path(out_dir) / "LATEST").write_text(result["run_id"], encoding="utf-8")
    return run_dir
