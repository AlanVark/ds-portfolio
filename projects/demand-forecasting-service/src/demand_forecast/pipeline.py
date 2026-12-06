"""End-to-end batch job: snapshot -> contract -> cleaning -> node panel -> rolling backtest -> release gate
-> registry -> batch forecast -> capacity recommendations -> monitoring -> versioned artifacts."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .backtest import RECON_METHODS, candidate_series, peak_flags, run_backtest
from .capacity import capacity_plan, compare_policies, cost_curve, labour_hours, warehouse_day
from .cleaning import clean_m5
from .config import Config
from .contracts import validate_m5
from .evaluation import release_gate, score, score_by
from .failure import cold_start_case, unexpected_peak_case
from .features import node_scale
from .forecasters import BASELINE, fit_model, hierarchy_share_forecast, predict_model
from .hierarchy import backtest_origins, build_panel, coherence_error, reconcile, shrink_covariance
from .m5io import m5_to_long
from .monitoring import collect_alerts, freshness, input_drift, rolling_accuracy
from .probabilistic import apply_quantiles, expanding_conformal, qcol, residual_table
from .registry import load_model, save_model

log = logging.getLogger("demand_forecast")


def run_id_for(sales: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame, cfg: Config) -> str:
    """sha256(data hash + config + package version)[:12]: same inputs -> same id."""
    h = hashlib.sha256()
    for df in (sales, calendar, prices):
        h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
        h.update(",".join(map(str, df.columns)).encode())
    h.update(json.dumps(cfg.model_dump(mode="json"), sort_keys=True).encode())
    h.update(__version__.encode())
    return h.hexdigest()[:12]


def prepare(sales: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame, cfg: Config) -> dict:
    """Contract -> long table -> cleaning -> node panel (shared by `validate`, `run` and tests)."""
    out = validate_snapshot(sales, calendar, prices, cfg)
    clean, clog = out["clean"], out["cleaning_log"]
    panel, plog = build_panel(clean, cfg.backtest, cfg.cleaning)
    return {"contract": out["contract"], "clean": clean, "panel": panel,
            "cleaning_log": pd.concat([clog, plog], ignore_index=True)}


def validate_snapshot(sales: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame, cfg: Config) -> dict:
    """Contract checks + cleaning only (no history-length requirement): what `validate` runs."""
    contract = validate_m5(sales, calendar, prices)
    log.info("contract ok: %d series, %d sales days", contract.n_series, contract.n_sales_days)
    long = m5_to_long(sales, calendar, prices)
    clean, clog = clean_m5(long, calendar, prices, cfg.cleaning)
    return {"contract": contract, "clean": clean, "cleaning_log": clog}


def _forecast_dict(bt: pd.DataFrame, model: str, nodes: list[str], H: int) -> dict[int, np.ndarray]:
    d = bt[(bt["model"] == model) & (bt["recon"] == "base")]
    order = {n: i for i, n in enumerate(nodes)}
    out = {}
    for o, g in d.groupby("origin"):
        a = np.zeros((len(nodes), H))
        a[g["node"].map(order).to_numpy(), g["h"].to_numpy() - 1] = g["yhat"].to_numpy()
        out[int(o)] = a
    return out


def _planted_vs_found(truth: dict, clog: pd.DataFrame) -> list[dict]:
    got = dict(zip(clog["rule"], clog["count"], strict=True))
    pairs = [("duplicate series rows -> item-days", "duplicate_item_days", None),
             ("negative cells", "negative_sales_cells", len(truth.get("negative_cells", []))),
             ("missing cells", "missing_sales_cells", len(truth.get("missing_cells", []))),
             ("gap days (all series)", "calendar_gap_cells", None),
             ("price-gap weeks", "price_gap_cells", len(truth.get("price_gap_cells", []))),
             ("stockout runs", "stockout_proxy_cells", len(truth.get("stockouts", []))),
             ("gross keying errors", "item_gross_error_cells", len(truth.get("gross_errors", [])))]
    return [{"issue": a, "planted": p, "rule": r, "found": int(got.get(r, 0))} for a, r, p in pairs]


def run(sales: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame, cfg: Config,
        out_dir: str | Path, truth: dict | None = None) -> dict:
    """Run the whole job; writes the model registry under ``out_dir/<run_id>/registry`` and returns the
    result dict (tables under the private ``_tables`` key are written by ``write_artifacts``)."""
    run_id = run_id_for(sales, calendar, prices, cfg)
    run_dir = Path(out_dir) / run_id
    prep = prepare(sales, calendar, prices, cfg)
    panel, clog = prep["panel"], prep["cleaning_log"]
    H, bt_cfg, prob = cfg.backtest.horizon, cfg.backtest, cfg.probabilistic
    cr = cfg.capacity.critical_ratio
    taus = sorted(set(prob.quantiles) | set(cfg.capacity.tau_grid) | {round(cr, 4)})

    bt = run_backtest(panel, cfg)
    origins = backtest_origins(panel.n_obs, bt_cfg)
    eval_origins = origins[bt_cfg.min_calib_origins:]
    cands = candidate_series(bt, cfg)
    qd = {k: expanding_conformal(v, taus, prob.bucket_days, bt_cfg.min_calib_origins)
          for k, v in cands.items()}
    lvl = cfg.gate.level
    gate_metrics = {k: score(v[v["level"] == lvl], prob.quantiles) for k, v in qd.items()}
    gate = release_gate(gate_metrics, BASELINE, cfg.gate.min_improvement)
    champ = gate["champion"]
    log.info("release gate: %s", gate["reason"])

    allq = pd.concat([v.assign(model=k) for k, v in qd.items()], ignore_index=True)
    by_model = score_by(allq[allq["level"] == lvl], ["model"], prob.quantiles)
    by_level = score_by(allq, ["model", "level"], prob.quantiles)
    by_h = score_by(allq[allq["level"] == lvl], ["model", "h"], prob.quantiles)
    by_peak = score_by(allq[allq["level"] == lvl], ["model", "peak"], prob.quantiles)
    by_node = score_by(qd[champ][qd[champ]["level"] == lvl], ["node"], prob.quantiles)
    per_origin = score_by(allq[allq["level"] == lvl], ["model", "origin_date"], prob.quantiles)
    ev = bt[bt["origin"].isin(eval_origins)]
    recon = score_by(ev[ev["model"] != BASELINE], ["model", "recon", "level"])
    coh = {}
    coh_model = champ if champ != BASELINE else cfg.models.candidates[0]
    for meth in ("base", *RECON_METHODS):
        sub = ev[(ev["model"] == coh_model) & (ev["recon"] == meth)]
        errs = []
        for _o, g in sub.groupby(["origin", "h"]):
            v = g.set_index("node").loc[panel.nodes, "yhat"].to_numpy()
            errs.append(coherence_error(v[:, None], panel.S))
        coh[meth] = float(max(errs))

    # ---- simulated capacity decision on the evaluated origins (store level)
    keys = ["origin", "node", "h"]
    cs_ = qd[champ][qd[champ]["level"] == "store"].sort_values(keys).reset_index(drop=True)
    bs_ = qd[BASELINE][qd[BASELINE]["level"] == "store"].sort_values(keys).reset_index(drop=True)
    uph = cfg.capacity.units_per_hour
    crq = qcol(round(cr, 4))
    policies = {"seasonal_naive_point": labour_hours(bs_["yhat"], uph),
                "champion_p50": labour_hours(cs_[qcol(0.5)], uph),
                "champion_cost_optimal": labour_hours(cs_[crq], uph),
                "seasonal_naive_cost_optimal": labour_hours(bs_[crq], uph)}
    blocks = (cs_["origin"].astype(str) + "|" + cs_["node"]).to_numpy()
    policy_cmp = compare_policies(policies, cs_["y"].to_numpy(), blocks, "seasonal_naive_point", cfg.capacity)
    grid = sorted(set(cfg.capacity.tau_grid) | {round(cr, 4)})
    curves = [cost_curve(cs_, grid, cfg.capacity).assign(model=champ)]
    if champ != BASELINE:
        curves.append(cost_curve(bs_, grid, cfg.capacity).assign(model=BASELINE))
    curve = pd.concat(curves, ignore_index=True)

    # ---- final fit at the last observed day -> registry -> reload -> batch forecast
    origin_f = panel.n_obs - 1
    state = fit_model(champ, panel, origin_f, cfg)
    full = cands[champ]
    table = residual_table(full[full["t"] <= origin_f], taus, prob.bucket_days)
    meta = {"run_id": run_id, "model": champ, "forecast_origin": str(panel.dates[origin_f].date()),
            "origin_index": origin_f, "horizon": H, "nodes": panel.nodes,
            "reconciliation": cfg.hierarchy.reconciliation if champ != BASELINE else "none",
            "gate": {"champion": champ, "fallback": gate["fallback"], "reason": gate["reason"]},
            "residual_quantiles": table.to_dict(orient="records"), "package_version": __version__}
    version = save_model(run_dir / "registry", champ, state, meta)
    name_l, state_l, meta_l = load_model(run_dir / "registry", "champion")
    raw = predict_model(name_l, state_l, panel, int(meta_l["origin_index"]), cfg)
    same = bool(np.allclose(raw, predict_model(champ, state, panel, origin_f, cfg)))
    if champ != BASELINE and cfg.hierarchy.reconciliation != "none":
        fcd = _forecast_dict(bt, champ, panel.nodes, H)
        res = [(panel.y[:, o + 1:o + H + 1] - f).T for o, f in fcd.items()]
        W = shrink_covariance(np.vstack(res)) if cfg.hierarchy.reconciliation == "mint_shrink" else None
        final = reconcile(raw, panel.S, cfg.hierarchy.reconciliation, W)
    else:
        final = raw
    t_f = np.arange(origin_f + 1, origin_f + H + 1)
    if t_f[-1] >= len(panel.dates):
        raise ValueError("calendar must extend at least one horizon past the last sales day")
    fc = pd.DataFrame({"node": np.repeat(panel.nodes, H), "level": np.repeat(panel.levels, H),
                       "h": np.tile(np.arange(1, H + 1), len(panel.nodes)), "yhat": final.ravel(),
                       "scale": np.repeat(node_scale(panel, origin_f), H)})
    cold_rows = []
    for store, info in panel.cold.items():
        if info["state"] not in panel.nodes or origin_f - info["first"] + 1 < 1:
            continue
        p = panel.nodes.index(info["state"])
        f = hierarchy_share_forecast(info["y_train"], panel.y_train[p], final[p], origin_f)
        w = info["y_train"][max(info["first"], origin_f - 27):origin_f + 1]
        cold_rows.append(pd.DataFrame({"node": store, "level": "store", "h": np.arange(1, H + 1), "yhat": f,
                                       "scale": max(float(np.nanmean(w)), 1.0), "cold_start": True}))
    fc["cold_start"] = False
    fc = pd.concat([fc, *cold_rows], ignore_index=True)
    fc = apply_quantiles(fc, table, taus, prob.bucket_days)
    fc.insert(0, "forecast_origin", str(panel.dates[origin_f].date()))
    fc["target_date"] = panel.dates[origin_f + fc["h"].to_numpy()].strftime("%Y-%m-%d")
    fc["model_version"] = np.where(fc["cold_start"], version + "+hierarchy_share", version)
    fc = fc.rename(columns={"h": "horizon"})
    base_q = [qcol(t) for t in prob.quantiles]
    keep_q = base_q + ([crq] if crq not in base_q else [])
    fc_out = fc[["node", "level", "forecast_origin", "target_date", "horizon", "model_version", "cold_start",
                 "yhat", *keep_q]]
    plan = capacity_plan(fc_out[fc_out["level"] == "store"], round(cr, 4), cfg.capacity)

    # ---- monitoring
    last_date = panel.dates[panel.n_obs - 1]
    as_of = pd.Timestamp(cfg.data.as_of) if cfg.data.as_of else last_date
    fresh = freshness(last_date, as_of, cfg.monitoring.max_staleness_days)
    drift = input_drift(panel, cfg.monitoring)
    acc = rolling_accuracy(per_origin, champ, BASELINE)
    alerts = collect_alerts(fresh, drift, acc, cfg.monitoring.max_alerts)

    # ---- failure cases
    peak_case = unexpected_peak_case(cs_, panel)
    cold_case = cold_start_case(panel, cands[champ], cfg)

    cr_row = curve[(curve["model"] == champ)].set_index("tau")["mean_cost"]
    result = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_version": __version__,
        "config": cfg.model_dump(mode="json"),
        "contract": prep["contract"].as_dict(),
        "cleaning_log": clog.to_dict(orient="records"),
        "planted_vs_found": _planted_vs_found(truth, clog) if truth else None,
        "panel": {"n_nodes": len(panel.nodes), "levels": {lv: int((panel.levels == lv).sum())
                                                          for lv in ("total", "state", "store", "store_cat")},
                  "n_obs_days": int(panel.n_obs), "first_date": str(panel.dates[0].date()),
                  "last_sales_date": str(last_date.date()), "cold_start_stores": list(panel.cold),
                  "calendar_peak_days_in_eval": int(
                      peak_flags(panel)[eval_origins[0] + 1:panel.n_obs].sum())},
        "backtest": {"origins": [str(panel.dates[o].date()) for o in origins],
                     "evaluated_origins": [str(panel.dates[o].date()) for o in eval_origins],
                     "horizon": H, "calibration": f"expanding; first {bt_cfg.min_calib_origins} origins "
                                                  "only calibrate"},
        "gate": gate,
        "metrics": {"by_model": by_model.to_dict(orient="records"),
                    "by_level": by_level.to_dict(orient="records"),
                    "by_peak": by_peak.to_dict(orient="records"),
                    "per_origin": per_origin.to_dict(orient="records"),
                    "reconciliation": recon.to_dict(orient="records"), "coherence_max_abs_error": coh},
        "capacity": {"critical_ratio": cr, "cost_under_per_hour": cfg.capacity.cost_under_per_hour,
                     "cost_over_per_hour": cfg.capacity.cost_over_per_hour, "units_per_hour": uph,
                     "simulated": True, "policies": policy_cmp,
                     "best_tau_on_grid": float(cr_row.idxmin()),
                     "cost_curve": curve.to_dict(orient="records")},
        "forecast": {"forecast_origin": str(last_date.date()), "model_version": version, "model": champ,
                     "n_rows": int(len(fc_out)), "registry_roundtrip_identical": same,
                     "quantiles": keep_q},
        "monitoring": {"freshness": fresh, "input_drift": drift, "rolling_accuracy": acc, **alerts},
        "failure_cases": {"unexpected_peak": peak_case, "cold_start": cold_case,
                          "planted": {k: truth[k] for k in ("unexpected_peak", "cold_start_store")
                                      if truth and k in truth}},
    }
    result["_tables"] = {"cleaning_log": clog, "metrics_by_model": by_model, "metrics_by_level": by_level,
                         "metrics_by_horizon": by_h, "metrics_by_peak": by_peak, "metrics_by_node": by_node,
                         "reconciliation": recon, "cost_curve": curve, "forecasts": fc_out,
                         "capacity_recommendations": plan,
                         "warehouse_day": warehouse_day(panel, cfg.capacity),
                         "backtest_store_champion": cs_[["origin_date", "node", "date", "h", "y", "yhat",
                                                         *[qcol(t) for t in prob.quantiles], "peak"]],
                         "backtest_store_baseline": bs_[["origin_date", "node", "date", "h", "y", "yhat"]]}
    return result


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(o).date())
    raise TypeError(str(o))


def _finite(o):
    """Replace NaN/inf with None recursively so results.json is strict JSON (and API-safe)."""
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if isinstance(o, (float, np.floating)) and not np.isfinite(o):
        return None
    return o


def write_artifacts(result: dict, out_dir: str | Path) -> Path:
    """Write results.json, CSV tables, charts and the HTML/Markdown report; update LATEST."""
    from .report import write_report  # local import keeps matplotlib off the API path

    run_dir = Path(out_dir) / result["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    tables = result.pop("_tables")
    for name, df in tables.items():
        df.to_csv(run_dir / f"{name}.csv", index=False)
    with open(run_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(_finite(result), fh, indent=2, default=_jsonable, allow_nan=False)
    write_report(result, tables, run_dir)
    (Path(out_dir) / "LATEST").write_text(result["run_id"], encoding="utf-8")
    result["_tables"] = tables
    return run_dir
