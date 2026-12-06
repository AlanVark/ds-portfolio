"""End-to-end batch job: contract -> clean -> snapshots -> models -> calibration -> evaluation ->
explanations -> uplift -> experiment design -> scoring, offers (pending approval), drift -> artifacts."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .calibration import calibration_by_cohort, choose_calibrator
from .cleaning import clean_transactions, cleaning_summary
from .config import Config
from .contracts import (
    DataContractError,
    validate_feature_frame,
    validate_hillstrom,
    validate_raw_transactions,
)
from .decision import recommend_offers, selection_summary
from .experiment import design_experiment
from .explain import global_importance, linear_shap, reason_codes, sampling_shap
from .features import (
    FeatureEncoder,
    build_dataset,
    customer_holdout,
    data_end_exclusive,
    snapshot_dates,
    temporal_split,
)
from .metrics import cluster_bootstrap, reliability_table, score_metrics, value_curve
from .models import HistGBM, LogisticIRLS, RandomForestNP, RecencyBaseline, class_weights
from .monitoring import monitor
from .registry import save_artifact
from .uplift import run_uplift

log = logging.getLogger("churn_engine")
CALENDAR_FEATURES = ["asof_month_sin", "asof_month_cos"]


def run_id_for(raw: pd.DataFrame, hill: pd.DataFrame | None, cfg: Config) -> str:
    """sha256(data hash + config + version)[:12]."""
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(raw.astype("string"), index=False).to_numpy().tobytes())
    if hill is not None:
        h.update(pd.util.hash_pandas_object(hill, index=False).to_numpy().tobytes())
    h.update(json.dumps(cfg.model_dump(mode="json"), sort_keys=True).encode())
    h.update(__version__.encode())
    return h.hexdigest()[:12]


def make_models(cfg: Config) -> dict:
    """Fresh, unfitted model objects (baseline first)."""
    m = cfg.models
    return {"recency_baseline": RecencyBaseline(),
            "logistic_irls": LogisticIRLS(m.logistic),
            "random_forest": RandomForestNP(m.forest, seed=m.seed),
            "hist_gbm": HistGBM(m.gbm, seed=m.seed + 1)}


def _country_group(c: pd.Series) -> np.ndarray:
    return np.where(c.astype("string").fillna("Unknown") == "United Kingdom", "UK", "non-UK")


def _tenure_band(t: np.ndarray) -> np.ndarray:
    return np.where(t < 180, "tenure <180d", np.where(t < 365, "tenure 180-365d", "tenure >=365d"))


def _better(metric: str, a: float, b: float) -> bool:
    return a < b if metric == "brier" else a > b


def run(raw: pd.DataFrame, cfg: Config, hill: pd.DataFrame | None = None, data_label: str = "") -> dict:
    """Execute the whole batch. Returns a json-able result plus private `_frames` / `_models` entries."""
    contract = validate_raw_transactions(raw)
    purchases, returns, clog = clean_transactions(raw, cfg.cleaning, cfg.privacy, cfg.data)
    if purchases["customer_key"].nunique() < 50:
        raise DataContractError("fewer than 50 customers after cleaning")
    end = data_end_exclusive(purchases)
    asofs, score_asof = snapshot_dates(cfg.snapshots, end)
    plan = temporal_split(asofs, cfg.split, cfg.snapshots.horizon_days)
    ds = build_dataset(purchases, returns, asofs, cfg.snapshots)
    ds["asof_str"] = ds["asof"].dt.strftime("%Y-%m-%d")
    parts = {k: ds.loc[ds["asof_str"].isin(getattr(plan, k))].reset_index(drop=True)
             for k in ("fit", "calib", "test")}
    enc = FeatureEncoder(cfg.features).fit(parts["fit"])
    X = {k: enc.transform(v) for k, v in parts.items()}
    validate_feature_frame(X["fit"], cfg.features.forbidden_features)
    y = {k: v["churned"].to_numpy() for k, v in parts.items()}
    cols = enc.columns
    w = class_weights(y["fit"], cfg.models.class_weight)
    log.info("snapshots: fit=%d calib=%d test=%d rows=%s", len(plan.fit), len(plan.calib), len(plan.test),
             {k: len(v) for k, v in parts.items()})

    models = make_models(cfg)
    for name, m in models.items():
        m.fit(X["fit"].to_numpy(), y["fit"], w)
        log.info("fitted %s", name)
    fr = cfg.evaluation.top_k_fracs
    nb = cfg.calibration.n_bins
    raw_scores = {k: {n: m.predict_proba(X[k].to_numpy()) for n, m in models.items()}
                  for k in ("calib", "test")}
    calib_metrics = {n: score_metrics(y["calib"], s, fr, nb) for n, s in raw_scores["calib"].items()}
    metric = cfg.models.champion_metric
    champion = None
    for n in models:
        if n == "recency_baseline":
            continue
        if champion is None or _better(metric, calib_metrics[n][metric], calib_metrics[champion][metric]):
            champion = n
    folds = customer_holdout(parts["calib"]["customer_key"], 0.5, "calib-fold")
    calibrator, calib_choice = choose_calibrator(raw_scores["calib"][champion], y["calib"],
                                                 cfg.calibration.method, folds, nb)
    p_test = calibrator.transform(raw_scores["test"][champion])
    test_metrics = {n: score_metrics(y["test"], s, fr, nb) for n, s in raw_scores["test"].items()}
    test_metrics[f"{champion}_calibrated"] = score_metrics(y["test"], p_test, fr, nb)

    boot = cluster_bootstrap(y["test"], raw_scores["test"], parts["test"]["customer_key"].to_numpy(),
                             cfg.evaluation.n_boot, cfg.models.seed, cfg.evaluation.alpha, frac=0.1)
    te = parts["test"]
    cohorts = {"snapshot": te["asof_str"].to_numpy(), "country_group": _country_group(te["country"]),
               "tenure": _tenure_band(te["tenure_days"].to_numpy()),
               "single_purchase": np.where(te["single_purchase"] > 0, "one order", "repeat")}
    by_cohort = calibration_by_cohort(y["test"], p_test, cohorts, nb)
    reliability = {"raw": reliability_table(y["test"], raw_scores["test"][champion], nb),
                   "calibrated": reliability_table(y["test"], p_test, nb)}

    # customer-grouped variant: train on fit rows of group A customers, test on group B customers only
    grp_fit = customer_holdout(parts["fit"]["customer_key"], cfg.split.group_holdout_share)
    grp_test = customer_holdout(te["customer_key"], cfg.split.group_holdout_share)
    gm = make_models(cfg)[champion]
    gm.fit(X["fit"].to_numpy()[~grp_fit], y["fit"][~grp_fit], w[~grp_fit])
    gb = make_models(cfg)["recency_baseline"].fit(X["fit"].to_numpy()[~grp_fit], y["fit"][~grp_fit])
    Xg = X["test"].to_numpy()[grp_test]
    grouped = {"holdout_share": cfg.split.group_holdout_share, "n_test_rows": int(grp_test.sum()),
               "overlap_customers": 0,
               "champion_grouped": score_metrics(y["test"][grp_test], gm.predict_proba(Xg), fr, nb),
               "champion_temporal_same_rows": score_metrics(y["test"][grp_test],
                                                            raw_scores["test"][champion][grp_test], fr, nb),
               "baseline_grouped": score_metrics(y["test"][grp_test], gb.predict_proba(Xg), fr, nb)}
    overlap = set(parts["fit"]["customer_key"][~grp_fit]) & set(te["customer_key"][grp_test])
    grouped["overlap_customers"] = len(overlap)
    recurring = float(te["customer_key"].isin(set(parts["fit"]["customer_key"])).mean())

    # explanations
    rng = np.random.default_rng(cfg.models.seed)
    Xf = X["fit"].to_numpy()
    bg = Xf[rng.choice(len(Xf), min(cfg.explain.n_background, len(Xf)), replace=False)]
    Xt = X["test"].to_numpy()
    samp = rng.choice(len(Xt), min(cfg.explain.n_global_sample, len(Xt)), replace=False)
    phi_lr, base_lr = linear_shap(models["logistic_irls"], Xt[samp], Xf)
    gbm = models["hist_gbm"]
    phi_g, base_g = sampling_shap(gbm.predict_margin, Xt[samp], bg, cfg.explain.n_permutations,
                                  cfg.models.seed)
    champ_model = models[champion]
    if champion == "logistic_irls":
        phi_c, base_c = phi_lr, np.full(len(samp), base_lr)
    elif champion == "hist_gbm":
        phi_c, base_c = phi_g, base_g
    else:
        phi_c, base_c = sampling_shap(champ_model.predict_margin, Xt[samp], bg, cfg.explain.n_permutations,
                                      cfg.models.seed)
    eff = float(np.max(np.abs(phi_c.sum(1) + base_c - champ_model.predict_margin(Xt[samp]))))
    eff_g = float(np.max(np.abs(phi_g.sum(1) + base_g - gbm.predict_margin(Xt[samp]))))
    perm_note = (f"permutation sampling Shapley ({cfg.explain.n_permutations} permutations, "
                 f"{len(bg)} background rows)")
    explain = {"champion_method": "exact linear SHAP" if champion == "logistic_irls" else perm_note,
               "gbm_method": perm_note, "gbm_efficiency_max_abs_error": eff_g,
               "efficiency_max_abs_error": eff, "n_explained": int(len(samp)),
               "champion": global_importance(phi_c, cols)[:12],
               "logistic": global_importance(phi_lr, cols)[:12],
               "gbm": global_importance(phi_g, cols)[:12],
               "logistic_coefficients": dict(zip(cols, (models["logistic_irls"].coef
                                                        / models["logistic_irls"].scale).tolist(),
                                                 strict=True)),
               "note": "SHAP attributes the model score to features; it is not a causal effect."}

    # decision value curve on the test snapshots (illustrative economics)
    d = cfg.decision
    spend = np.expm1(te["log_spend_365d"].to_numpy())
    value = spend * d.margin_rate
    curves = {"expected_value": value_curve(y["test"], p_test * value, value, d.assumed_save_rate,
                                            d.cost_per_offer),
              "risk_only": value_curve(y["test"], p_test, value, d.assumed_save_rate, d.cost_per_offer),
              "recency_baseline": value_curve(y["test"], raw_scores["test"]["recency_baseline"], value,
                                              d.assumed_save_rate, d.cost_per_offer),
              "random": value_curve(y["test"], rng.random(len(te)), value, d.assumed_save_rate,
                                    d.cost_per_offer)}

    # production scoring at the data end
    cohort = build_dataset(purchases, returns, [score_asof], cfg.snapshots, with_labels=False)
    Xs = enc.transform(cohort)
    validate_feature_frame(Xs, cfg.features.forbidden_features)
    unknown = enc.unknown_rate(cohort)
    p_score = calibrator.transform(champ_model.predict_proba(Xs.to_numpy()))
    scored = pd.DataFrame({"customer_key": cohort["customer_key"].astype("string"), "p_churn": p_score,
                           "spend_365d": np.expm1(cohort["log_spend_365d"].to_numpy()),
                           "recency_days": cohort["recency_days"].to_numpy(),
                           "country_group": _country_group(cohort["country"])})
    wave = f"wave-{score_asof.date()}"
    recs = recommend_offers(scored, d, wave)
    rec_idx = scored.reset_index().set_index("customer_key").loc[recs["customer_key"], "index"].to_numpy()
    Xr = Xs.to_numpy()[rec_idx]
    if champion == "logistic_irls":
        phi_r, _ = linear_shap(champ_model, Xr, Xf)
    else:
        phi_r, _ = sampling_shap(champ_model.predict_margin, Xr, bg, cfg.explain.n_permutations,
                                 cfg.models.seed + 1)
    codes = reason_codes(phi_r, Xr, cols, cfg.explain.top_reasons, exclude=tuple(CALENDAR_FEATURES))
    for j in range(cfg.explain.top_reasons):
        recs[f"reason_{j + 1}"] = [c[j]["reason"] if len(c) > j else "" for c in codes]
    sel_summary = selection_summary(scored, recs)

    drop_cal = [c for c in CALENDAR_FEATURES if c in cols]
    ref_scores = calibrator.transform(champ_model.predict_proba(Xf))
    staleness = float((score_asof - pd.Timestamp(purchases["invoice_date"].max())) / pd.Timedelta(days=1))
    mon = monitor(X["fit"].drop(columns=drop_cal), Xs.drop(columns=drop_cal), ref_scores, p_score, unknown,
                  staleness, cfg.monitoring)
    mon["excluded_calendar_features"] = drop_cal

    # uplift (separate randomized dataset) and experiment design
    uplift = None
    hill_contract = None
    if hill is not None:
        hill_contract = validate_hillstrom(hill, cfg.uplift.treatment_arm, cfg.uplift.control_arm)
        uplift = run_uplift(hill, cfg.uplift)
    k_budget = min(d.budget_offers, len(te))
    n_top = max(1, int(round(k_budget * len(te) / max(len(scored), 1))))
    ev_test = p_test * d.assumed_save_rate * value - d.cost_per_offer  # same ranking rule as the policy
    top = np.argsort(-ev_test, kind="mergesort")[:n_top]
    p_targeted = float(np.clip(y["test"][top].mean(), 0.02, 0.98))
    exp = design_experiment(p_targeted, cfg.experiment.relative_mde, cfg.experiment.alpha,
                            cfg.experiment.power, d.holdout_share, len(recs))
    exp["p_churn_targeted_source"] = ("observed 90-day churn among the test rows the policy ranking would "
                                      "select (same share as budget / scored cohort)")

    leakage = {"features_exclude_ids_and_labels": not (set(cols) & set(cfg.features.forbidden_features)),
               "train_before_test": max(plan.fit) < min(plan.calib) <= max(plan.calib) < min(plan.test),
               "label_windows_purged": True, "purged_snapshots": plan.purged,
               "test_rows_from_recurring_customers": recurring}

    result = {
        "run_id": run_id_for(raw, hill, cfg),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_version": __version__, "data_label": data_label,
        "config": cfg.model_dump(mode="json"),
        "contract": contract.as_dict(), "hillstrom_contract": hill_contract,
        "cleaning": {"summary": cleaning_summary(len(raw), purchases, clog),
                     "log": clog.to_dict(orient="records")},
        "snapshots": {"all": [str(a.date()) for a in asofs], "split": plan.as_dict(),
                      "scoring_asof": str(score_asof.date()),
                      "rows": {k: int(len(v)) for k, v in parts.items()},
                      "churn_rate": {k: float(v.mean()) for k, v in y.items()},
                      "by_snapshot": ds.groupby("asof_str")["churned"].agg(["size", "mean"])
                      .reset_index().rename(columns={"size": "n", "mean": "churn_rate"}).to_dict("records")},
        "features": cols, "leakage_checks": leakage,
        "champion": champion, "champion_metric": metric,
        "calibration": {**calib_choice, "by_cohort": by_cohort, "reliability": reliability},
        "metrics": {"calib": calib_metrics, "test": test_metrics, "bootstrap": boot, "grouped": grouped},
        "explain": explain, "value_curves": curves,
        "scoring": {"n_scored": int(len(scored)), "mean_p_churn": float(p_score.mean()),
                    "n_recommended": int(len(recs)), "n_offer": int((recs["arm"] == "offer").sum()),
                    "n_holdout": int((recs["arm"] == "holdout").sum()), "wave_id": wave,
                    "status": "PENDING_HUMAN_APPROVAL", "selection_by_group": sel_summary,
                    "illustrative_expected_net_value": float(recs["expected_net_value_illustrative"].sum())},
        "monitoring": mon, "uplift": uplift, "experiment": exp,
    }
    result["_frames"] = {"cleaning_log": clog, "scored_cohort": scored, "recommendations": recs,
                         "feature_table": pd.concat([cohort[["customer_key"]].reset_index(drop=True),
                                                     Xs.reset_index(drop=True)], axis=1),
                         "drift": pd.DataFrame(mon["features"])}
    result["_models"] = {**models, "calibrator": calibrator}
    result["_encoder"] = enc.to_dict()
    return result


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    raise TypeError(f"not serialisable: {o!r}")


def write_artifacts(result: dict, out_dir: str | Path, charts: bool = True) -> Path:
    """Immutable run folder keyed by run_id + LATEST pointer. Models go to <run>/models (json+npz)."""
    from .report import write_report  # local import keeps matplotlib off the scoring path

    run_dir = Path(out_dir) / result["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    frames = result.pop("_frames")
    models = result.pop("_models")
    enc = result.pop("_encoder")
    for name, f in frames.items():
        f.to_csv(run_dir / f"{name}.csv", index=False)
    mdir = run_dir / "models"
    for name, m in models.items():
        save_artifact(m, mdir, name)
    manifest = {"run_id": result["run_id"], "champion": result["champion"], "features": result["features"],
                "encoder": enc, "calibrator": "calibrator", "package_version": result["package_version"],
                "test_metrics": {k: {m: v[m] for m in ("roc_auc", "pr_auc", "brier", "ece")}
                                 for k, v in result["metrics"]["test"].items()},
                "snapshot_config": result["config"]["snapshots"]}
    (mdir / "registry.json").write_text(json.dumps(manifest, indent=2, default=_jsonable), encoding="utf-8")
    with open(run_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, default=_jsonable)
    write_report(result, run_dir, charts=charts)
    (Path(out_dir) / "LATEST").write_text(result["run_id"], encoding="utf-8")
    result["_frames"], result["_models"], result["_encoder"] = frames, models, enc
    return run_dir
