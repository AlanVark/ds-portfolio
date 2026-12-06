"""Self-contained HTML + Markdown report with embedded PNG charts (greys + one blue highlight)."""
from __future__ import annotations

import base64
import html
import io
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, GREY, LIGHT, BLUE, RED = "#111111", "#6B7280", "#D9D9D6", "#0066FF", "#E2231A"


def _fig(w=7.5, h=3.6):
    fig, ax = plt.subplots(figsize=(w, h), dpi=130)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, labelsize=8)
    return fig, ax


def _png(fig) -> bytes:
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def chart_calibration(result: dict) -> bytes:
    ai = result["ai4i"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), dpi=130)
    ax = axes[0]
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
        axes[1].spines[s].set_visible(False)
    ax.plot([0, 1], [0, 1], color=LIGHT, lw=1, ls="--", label="perfect calibration")
    rp = ai["reliability_plot"]
    for rows, col, lab, dx in ((rp["raw"], GREY, "GBM raw", 0.98),
                               (rp["calibrated"], BLUE, f"GBM + {result['config']['ai4i']['calibration']}", 1.02)):
        x = np.array([r["mean_pred"] for r in rows]) * dx
        y = np.array([r["obs_rate"] for r in rows])
        lo = y - np.array([r["obs_ci_low"] for r in rows])
        hi = np.array([r["obs_ci_high"] for r in rows]) - y
        ax.errorbar(x, y, yerr=[lo, hi], fmt="o-", ms=4, color=col, lw=1.3, capsize=2, label=lab)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("mean predicted probability (bin)", fontsize=8)
    ax.set_ylabel("observed failure rate, Wilson 95% CI", fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.tick_params(labelsize=7)
    p, yv = np.asarray(ai["_test_p"]), np.asarray(ai["_test_y"])
    o = np.argsort(-p, kind="stable")
    axes[1].plot(np.arange(1, len(p) + 1), np.cumsum(p[o]), color=BLUE, lw=1.6, label="expected (sum of p)")
    axes[1].plot(np.arange(1, len(p) + 1), np.cumsum(yv[o]), color=INK, lw=1.2, label="observed failures")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("processes ranked by calibrated risk", fontsize=8)
    axes[1].set_ylabel("cumulative failures", fontsize=8)
    axes[1].legend(frameon=False, fontsize=7, loc="upper left")
    axes[1].tick_params(labelsize=7)
    return _png(fig)


def chart_pr(result: dict) -> bytes:
    ai = result["ai4i"]
    fig, ax = _fig(5.6, 4.2)
    for key, col, lab in (("rule", LIGHT, "rule baseline"), ("logistic", GREY, "logistic (IRLS)"),
                          ("gbm", BLUE, "GBM (histogram)")):
        p, r = ai["_pr"][key]
        ax.step(np.r_[0, r], np.r_[1, p], where="post", color=col, lw=1.6,
                label=f"{lab}  AP={ai['models'][key]['pr_auc']['estimate']:.2f}")
    k = ai["alert_budget_k"]
    pk = ai["models"]["gbm"]["precision_at_k"]["estimate"]
    rk = ai["models"]["gbm"]["recall_at_k"]
    ax.scatter([rk], [pk], color=BLUE, zorder=5, s=25)
    ax.annotate(f"budget k={k}", (rk, pk), xytext=(6, 6), textcoords="offset points", fontsize=7)
    ax.set_xlabel("recall (test block)", fontsize=8)
    ax.set_ylabel("precision", fontsize=8)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    return _png(fig)


def chart_survival(result: dict) -> bytes:
    sv = result["survival"]
    fig, ax = _fig(7.0, 3.8)
    kf, kc = sv["_km"]["full"], sv["_km"]["censored"]
    ax.step(kf["time"], kf["survival"], where="post", color=INK, lw=1.4, label="KM, all 100 failures observed")
    ax.fill_between(kf["time"], kf["ci_low"], kf["ci_high"], step="post", color=LIGHT, alpha=0.6, lw=0)
    kn = sv["_km"]["naive"]
    ax.step(kn["time"], kn["survival"], where="post", color=GREY, lw=1.0, ls="--",
            label="naive: censored engines treated as failures")
    ax.step(kc["time"], kc["survival"], where="post", color=BLUE, lw=1.6,
            label=f"KM with {sv['censored_engines']} engines censored")
    w = sv["weibull_censored"]
    t = np.linspace(1, float(kf["time"].max()) * 1.05, 200)
    ax.plot(t, np.exp(-(t / w["scale"]) ** w["shape"]), color=BLUE, ls=":", lw=1.2,
            label=f"Weibull MLE on censored data (k={w['shape']:.2f}, scale={w['scale']:.0f})")
    ax.set_xlabel("engine age (cycles)", fontsize=8)
    ax.set_ylabel("share of engines still running", fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    return _png(fig)


def chart_lead_time(result: dict) -> bytes:
    per = result["cmapss"]["_per_engine"].copy()
    c = result["config"]["cmapss"]
    per = per.assign(lt=per["lead_time"].fillna(0)).sort_values("lt")
    fig, ax = _fig(7.0, 3.4)
    cols = [BLUE if x else RED for x in per["caught"]]
    ax.bar(range(len(per)), per["lt"], color=cols, width=0.7)
    ax.axhline(c["lead_time"], color=INK, lw=0.8, ls="--")
    ax.text(len(per) - 0.5, c["lead_time"] + 1, f"required lead L={c['lead_time']}", fontsize=7, ha="right")
    ax.set_xticks(range(len(per)))
    ax.set_xticklabels([str(u) for u in per["unit"]], fontsize=6)
    ax.set_xlabel("validation engine (never seen in training)", fontsize=8)
    ax.set_ylabel("cycles of warning before failure", fontsize=8)
    return _png(fig)


def chart_rul_scatter(result: dict) -> bytes:
    df = result["cmapss"]["_test_df"]
    fig, ax = _fig(5.0, 4.0)
    m = max(df["rul_true"].max(), df["pred_gbm"].max()) + 5
    ax.plot([0, m], [0, m], color=LIGHT, lw=1, ls="--")
    ax.scatter(df["rul_true"], df["pred_gbm"], s=12, color=BLUE, alpha=0.8)
    cap = result["config"]["cmapss"]["rul_cap"]
    ax.axhline(cap, color=GREY, lw=0.6, ls=":")
    ax.set_xlabel("true RUL at last observed cycle (official truth)", fontsize=8)
    ax.set_ylabel("predicted RUL (GBM, capped)", fontsize=8)
    return _png(fig)


def chart_failure_modes(result: dict) -> bytes:
    fm = [r for r in result["ai4i"]["failure_modes"] if r["test_failures"] > 0]
    fig, ax = _fig(6.0, 2.8)
    y = np.arange(len(fm))
    ax.barh(y, [r["test_failures"] for r in fm], color=LIGHT, label="test-block failures")
    ax.barh(y, [r["caught_at_threshold"] for r in fm], color=BLUE, height=0.45, label="flagged at cost threshold")
    ax.set_yticks(y)
    ax.set_yticklabels([r["mode"] for r in fm], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("failures (UDI 8001-10000)", fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    return _png(fig)


def _fm_title(fm: list[dict]) -> str:
    rows = [m for m in fm if m["test_failures"]]
    caught = [m["mode"] for m in rows if m["caught_at_threshold"] == m["test_failures"]]
    missed = [m["mode"] for m in rows if m["caught_at_threshold"] < m["test_failures"]]
    return (f"All {', '.join(caught) or 'none'} failures flagged; misses come from {', '.join(missed) or 'none'}")


def _f(v, nd=3):
    if v is None:
        return "n/a"
    if isinstance(v, str):
        return v
    return f"{v:,.{nd}f}"


def _ci(d, nd=3):
    if d.get("ci_low") is None:
        return _f(d["estimate"], nd)
    return f"{_f(d['estimate'], nd)} [{_f(d['ci_low'], nd)}, {_f(d['ci_high'], nd)}]"


def _table(headers, rows) -> tuple[str, str]:
    h = "<table><tr>" + "".join(f"<th>{html.escape(str(x))}</th>" for x in headers) + "</tr>"
    for r in rows:
        h += "<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in r) + "</tr>"
    h += "</table>"
    md = "| " + " | ".join(map(str, headers)) + " |\n|" + "---|" * len(headers) + "\n"
    md += "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)
    return h, md


def summary_numbers(result: dict) -> dict:
    """Headline numbers shared by the report, README and portfolio summary."""
    ai, cm = result["ai4i"], result["cmapss"]
    g, r = ai["models"]["gbm"], ai["models"]["rule"]
    return {
        "gbm_pr_auc": g["pr_auc"], "rule_pr_auc": r["pr_auc"], "logit_pr_auc": ai["models"]["logistic"]["pr_auc"],
        "gbm_p_at_k": g["precision_at_k"], "rule_p_at_k": r["precision_at_k"], "k": ai["alert_budget_k"],
        "gbm_rmse": cm["test"]["gbm"]["rmse"], "base_rmse": cm["test"]["mean_life_baseline"]["rmse"],
        "ridge_rmse": cm["test"]["ridge"]["rmse"], "gbm_phm": cm["test"]["gbm"]["phm08_score"],
        "recall_lead": cm["event_level"]["gbm"]["recall_at_lead"],
    }


def chi2_sf(x: float, df: int) -> float:
    """Chi-square survival function for df = 1, 2 or 3 (closed forms; no scipy needed)."""
    if x is None or x <= 0:
        return 1.0
    if df == 1:
        return math.erfc(math.sqrt(x / 2))
    if df == 2:
        return math.exp(-x / 2)
    if df == 3:
        return math.erfc(math.sqrt(x / 2)) + math.sqrt(2 * x / math.pi) * math.exp(-x / 2)
    raise ValueError("df must be 1, 2 or 3")


def decision_notes(result: dict) -> list[str]:
    """Plain-language inferences, each conditioned on the measured numbers of this run."""
    ai, cm, sv, cfg = result["ai4i"], result["cmapss"], result["survival"], result["config"]
    s = summary_numbers(result)
    g, rb = s["gbm_p_at_k"], s["rule_p_at_k"]
    n_fail = ai["split"]["test"]["failures"]
    diff = ai["precision_at_k_diff_gbm_minus_rule"]
    sig = diff["ci_low"] is not None and diff["ci_low"] > 0
    notes = [f"Under a budget of {s['k']} inspections per {ai['split']['test']['rows']:,} processes, the GBM ranking "
             f"fills {g['estimate']:.0%} of inspection slots with real failures versus {rb['estimate']:.0%} for the "
             f"rule baseline ({n_fail} test failures). Paired bootstrap difference "
             f"{diff['estimate']:+.2f} [{diff['ci_low']:+.2f}, {diff['ci_high']:+.2f}]: "
             f"{'the GBM advantage is clear of zero' if sig else 'the interval includes zero, so the gap is not settled'}."]
    pc = ai["policy_costs_test"]
    hdf = next((m["test_failures"] for m in ai["failure_modes"] if m["mode"] == "HDF"), 0)
    if pc["rule_flags"] < pc["gbm_cost_threshold"]:
        notes.append(
            "Without a budget, the two simple rules cost less than the GBM threshold at the illustrative "
            f"{cfg['costs']['missed_failure'] / cfg['costs']['inspection']:.0f}:1 cost ratio "
            f"({pc['rule_flags']:,.0f} vs {pc['gbm_cost_threshold']:,.0f})"
            + (" - the test block has no heat-dissipation failures, the one mode the rules ignore" if hdf == 0 else "")
            + ". Use the model to rank under a fixed budget, keep the rules as a guard-rail, and re-choose the "
            "threshold whenever the cost ratio or the failure mix changes.")
    else:
        notes.append(f"At the illustrative cost ratio the GBM threshold is the cheapest policy tested "
                     f"({pc['gbm_cost_threshold']:,.0f} vs {pc['rule_flags']:,.0f} for the rules).")
    gc = ai["models"]["gbm"]["calibration"]
    kind = cfg["ai4i"]["calibration"]
    if gc[kind]["brier"] > gc["uncalibrated"]["brier"]:
        notes.append(
            f"Recalibration ({kind}, fit on the calibration block) did not help on the test block: Brier "
            f"{gc['uncalibrated']['brier']:.4f} -> {gc[kind]['brier']:.4f}, ECE {gc['uncalibrated']['ece']:.4f} -> "
            f"{gc[kind]['ece']:.4f}. The boosted model was already close to calibrated and the failure rate "
            f"drifts between blocks ({ai['split']['calib']['failure_rate']:.2%} -> {ai['split']['test']['failure_rate']:.2%}). "
            "The calibrator stays in the serving path as a guard, and live calibration is monitored.")
    else:
        notes.append(f"Recalibration ({kind}) improved the test block: Brier {gc['uncalibrated']['brier']:.4f} -> "
                     f"{gc[kind]['brier']:.4f}.")
    ev = cm["event_level"]["gbm"]
    ratio = s["base_rmse"]["estimate"] / s["gbm_rmse"]["estimate"]
    notes.append(
        f"For engines, the GBM RUL model has test RMSE {s['gbm_rmse']['estimate']:.1f} cycles vs "
        f"{s['base_rmse']['estimate']:.1f} for the mean-life baseline ({ratio:.1f}x lower). On "
        f"{ev['engines']} held-out engines, {ev['recall_at_lead']:.0%} of failures were flagged at least "
        f"{cfg['cmapss']['lead_time']} cycles ahead (median lead {ev['median_lead_time']:.0f} cycles) with "
        + (f"{ev['false_alarms_per_engine_cycle']:.4f} early false alarms per engine-cycle"
           if ev["false_alarms_per_engine_cycle"] else "no early false alarms") + "; that is a small sample.")
    cox = sv.get("cox_full")
    if cox:
        p = chi2_sf(cox["lr_stat"], len(cox["beta"]))
        notes.append(
            f"Censoring matters: treating truncated engines as failures gives a median life of "
            f"{sv['naive_median_censored_as_failures']:.0f} cycles; Kaplan-Meier with censoring gives "
            f"{sv['km_median_censored']:.0f} (all-observed truth {sv['km_median_full']:.0f}). Early-life sensor "
            f"levels {'barely' if p > 0.05 else 'do'} predict lifetime (Cox likelihood-ratio p = {p:.2f}), so RUL "
            "has to come from the degradation trend.")
    notes.append("All data are synthetic (AI4I 2020) or simulated (C-MAPSS, telemetry stream). Nothing here is a "
                 "validated safety or engineering claim; costs are illustrative units, not realised savings.")
    return notes


def write_report(result: dict, run_dir: Path) -> None:
    """Write report.html (self-contained), report.md and the PNG charts into `run_dir`."""
    charts = {"calibration": chart_calibration(result), "pr_curve": chart_pr(result),
              "survival": chart_survival(result), "lead_time": chart_lead_time(result),
              "rul_scatter": chart_rul_scatter(result), "failure_modes": chart_failure_modes(result)}
    for k, v in charts.items():
        (run_dir / f"{k}.png").write_bytes(v)
    ai, cm, sv, pr, cfg = (result[k] for k in ("ai4i", "cmapss", "survival", "production", "config"))
    s = summary_numbers(result)
    src = f"Source: run {result['run_id']}, data = {result['data_source']}"

    clean_rows = [(e["table"], e["rule"], e["rows"], e["action"], e["detail"])
                  for e in ai["cleaning_log"] + cm["cleaning_log"]]
    t_clean = _table(["table", "rule", "rows", "action", "detail"], clean_rows)
    mrows = []
    for name, lab in (("rule", "Rule baseline (wear > limit, power band)"), ("logistic", "Logistic, L2 (IRLS)"),
                      ("gbm", "Histogram GBM")):
        m = ai["models"][name]
        calk = cfg["ai4i"]["calibration"]
        mrows.append((lab, _ci(m["pr_auc"]), _f(m["roc_auc"]), _ci(m["precision_at_k"]), _f(m["recall_at_k"]),
                      _f(m["calibration"][calk]["brier"], 4), _f(m["calibration"][calk]["ece"], 4)))
    t_models = _table(["model", "PR-AUC [95% CI]", "ROC-AUC", f"precision@{ai['alert_budget_k']} [95% CI]",
                       f"recall@{ai['alert_budget_k']}", "Brier (cal.)", "ECE (cal.)"], mrows)
    gcal = ai["models"]["gbm"]["calibration"]
    t_cal = _table(["GBM probabilities", "Brier", "ECE"],
                   [(k, _f(v["brier"], 4), _f(v["ece"], 4)) for k, v in gcal.items()])
    pc = ai["policy_costs_test"]
    dg, dr = ai["decision"]["gbm"], ai["decision"]["rule_flags"]
    t_cost = _table(["policy (test block, 2,000 processes)", "inspections", "missed failures", "cost (illustrative)"], [
        ("inspect nothing", 0, int(ai["split"]["test"]["failures"]), _f(pc["inspect_none"], 0)),
        ("rule flags", dr["test"]["alerts"], dr["test"]["fn"], _f(pc["rule_flags"], 0)),
        (f"GBM top-k (k={ai['alert_budget_k']})", ai["alert_budget_k"],
         int(round(ai["split"]["test"]["failures"] * (1 - ai["models"]["gbm"]["recall_at_k"]))),
         _f(pc["gbm_top_k_budget"], 0)),
        (f"GBM cost threshold p >= {dg['threshold']:.3f}", dg["test"]["alerts"], dg["test"]["fn"],
         _f(pc["gbm_cost_threshold"], 0)),
    ])
    t_seg = _table(["type", "n", "failures", "rate", "mean p", "PR-AUC", "precision@k", "k", "Brier", "recall@thr"],
                   [(r["type"], r["n"], r["failures"], _f(r["failure_rate"], 4), _f(r["mean_p"], 4), _f(r["pr_auc"]),
                     _f(r["precision_at_k"]), r["k"], _f(r["brier"], 4), _f(r["recall_at_cost_threshold"]))
                    for r in ai["segments"]])
    t_fm = _table(["mode", "test failures", "flagged at threshold", "in top-k", "mean p"],
                  [(r["mode"], r["test_failures"], r["caught_at_threshold"], r["caught_in_top_k"], _f(r["mean_p"]))
                   for r in ai["failure_modes"]])
    crow = []
    for name, lab in (("mean_life_baseline", "Mean-life baseline"), ("ridge", "Ridge"), ("gbm", "Histogram GBM")):
        t, v, e = cm["test"][name], cm["validation"][name], cm["event_level"][name]
        crow.append((lab, _f(v["rmse_capped_all_cycles"], 1), _ci(t["rmse"], 1), _f(t["phm08_score"], 0),
                     _f(e["recall_at_lead"], 2), _f(e["median_lead_time"], 1), _f(e["false_alarms_per_engine_cycle"], 4)))
    t_cm = _table(["model", "val RMSE (capped, all cycles)", "test RMSE [95% CI]", "PHM08 score",
                   f"recall, lead >= {cfg['cmapss']['lead_time']}", "median lead", "false alarms / engine-cycle"], crow)
    cox = sv.get("cox_full", {})
    t_sv = _table(["quantity", "value"], [
        ("engines / censored (truncation demo)", f"{sv['n_engines']} / {sv['censored_engines']}"),
        ("KM median life, all observed", _f(sv["km_median_full"], 0)),
        ("KM median life, with censoring", _f(sv["km_median_censored"], 0)),
        ("naive median treating censored as failures", _f(sv["naive_median_censored_as_failures"], 0)),
        ("naive median dropping censored engines", _f(sv["naive_median_drop_censored"], 0)),
        ("Weibull shape / scale (all observed)", f"{sv['weibull_full']['shape']:.2f} / {sv['weibull_full']['scale']:.1f}"),
        ("Weibull shape / scale (censored)", f"{sv['weibull_censored']['shape']:.2f} / {sv['weibull_censored']['scale']:.1f}"),
        ("Cox covariates (mean of first cycles)", ", ".join(sv["cox_covariates"])),
        ("Cox hazard ratio per SD", ", ".join(f"{h:.2f}" for h in cox.get("hazard_ratio_per_sd", []))),
        ("Cox z-values", ", ".join(f"{z:.2f}" for z in cox.get("z", []))),
        ("Cox LR statistic (3 df) / in-sample C", f"{_f(cox.get('lr_stat'), 2)} / {_f(sv.get('cox_concordance_in_sample'))}"),
    ])
    t_ing = _table(["ingestion rule", "rows", "action"], [(e["rule"], e["rows"], e["action"]) for e in pr["ingestion_log"]])
    mon_rows = []
    for ph, m in pr["monitoring"].items():
        ch = m["checks"]
        mon_rows.append((ph, _f(ch["calibration_ece"]["value"], 4), _f(ch["score_psi"]["value"], 3),
                         _f(ch["feature_psi:torque_nm"]["value"], 3), _f(ch["false_alarm_rate"]["value"], 3),
                         _f(m.get("pr_auc")), m["action"]))
    t_mon = _table(["phase", "ECE", "score PSI", "torque PSI", "false-alarm rate", "PR-AUC", "action"], mon_rows)
    can = pr.get("canary") or {}
    q = pr["queue_outcomes"]

    meaning = decision_notes(result)
    img = {k: base64.b64encode(v).decode() for k, v in charts.items()}

    def fig(key, title, note):
        return (f"<h3>{html.escape(title)}</h3><img alt='{key}' src='data:image/png;base64,{img[key]}'>"
                f"<p class=src>{html.escape(note)}. {html.escape(src)}.</p>")

    gb = ai["models"]["gbm"]
    figs = {
        "pr_curve": fig('pr_curve', f"GBM average precision {gb['pr_auc']['estimate']:.2f} vs {ai['models']['logistic']['pr_auc']['estimate']:.2f} (logistic) and {ai['models']['rule']['pr_auc']['estimate']:.2f} (rules)", 'Precision-recall on the test block'),
        "calibration": fig('calibration', f"Calibrated GBM: ECE {gcal[cfg['ai4i']['calibration']]['ece']:.4f} on the test block", 'Left: reliability diagram (bins 0/0.2/1/5/20/50/100%, symlog axes). Right: cumulative expected vs observed failures on the test block'),
        "failure_modes": fig('failure_modes', _fm_title(ai['failure_modes']), 'Failure modes, test block, evaluation only'),
        "lead_time": fig('lead_time', f"{cm['event_level']['gbm']['recall_at_lead']:.0%} of held-out engines were warned at least {cfg['cmapss']['lead_time']} cycles before failure", 'Lead time of the first GBM alert per validation engine (blue = met the lead-time requirement, red = missed)'),
        "rul_scatter": fig('rul_scatter', f"Official test engines: RMSE {s['gbm_rmse']['estimate']:.1f} cycles; predictions above {cfg['cmapss']['rul_cap']} are capped by design", 'Official test engines'),
        "survival": fig('survival', f"With {sv['censored_engines']} engines censored, Kaplan-Meier median life is {_f(sv['km_median_censored'], 0)} cycles (all-observed: {_f(sv['km_median_full'], 0)})", 'Training engine lifetimes (all 100 failures observed in FD001); censored copy created by an independent random observation cut-off'),
    }
    page = f"""<!DOCTYPE html><html lang=en><head><meta charset=UTF-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Predictive maintenance report {result['run_id']}</title>
<style>body{{font:15px/1.5 Archivo,Arial,system-ui,sans-serif;color:{INK};max-width:960px;margin:40px auto;padding:0 20px}}
h1{{font-size:clamp(24px,4vw,36px);margin:0 0 4px}}h2{{border-top:1px solid {INK};padding-top:10px;margin-top:36px}}
h3{{font-size:15px;margin:22px 0 6px}}.dec{{border-left:4px solid {BLUE};padding:8px 14px;margin:20px 0}}
table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border-bottom:1px solid {LIGHT};padding:5px 8px;text-align:left;vertical-align:top}}
th{{border-bottom:1px solid {INK}}}img{{max-width:100%}}.src,small{{color:{GREY};font-size:12px}}.fail{{color:{RED}}}</style></head><body>
<h1>Predictive maintenance: who to inspect first, and how long engines have left</h1>
<small>run {result['run_id']} &middot; {result['created_at']} &middot; v{result['package_version']} &middot; data: {html.escape(result['data_source'])}</small>
<div class=dec><b>Decision.</b> With a fixed inspection budget, rank devices by calibrated failure risk (GBM):
precision@{s['k']} = {_ci(gb['precision_at_k'], 2)} vs {_ci(ai['models']['rule']['precision_at_k'], 2)} for the rule baseline.
Plan engine maintenance from predicted RUL: test RMSE {_ci(s['gbm_rmse'], 1)} cycles vs {_f(s['base_rmse']['estimate'], 1)} for the mean-life baseline.</div>
<h2>What this means</h2><ul>{''.join(f'<li>{html.escape(m)}</li>' for m in meaning)}</ul>
<h2>1. Data cleaning (counted, every rule)</h2>{t_clean[0]}
<p class=src>AI4I 2020 (UCI, CC BY 4.0, synthetic in origin) and NASA C-MAPSS FD001 (simulated turbofan engines). Failure-mode flags are evaluation-only.</p>
<h2>2. Failure-risk classifier (AI4I 2020)</h2>
<p>Time-ordered split by UDI: train {ai['split']['train']['udi_range']}, calibration {ai['split']['calib']['udi_range']}, test {ai['split']['test']['udi_range']}
(failure rates {ai['split']['train']['failure_rate']:.2%} / {ai['split']['calib']['failure_rate']:.2%} / {ai['split']['test']['failure_rate']:.2%}: the base rate falls over time).
A stratified random split gives GBM PR-AUC {_f(ai['stratified_split_gbm_pr_auc'])}, higher than the time split, which shows how a random split flatters the model.</p>
{t_models[0]}
<p class=src>Bootstrap ({cfg['n_boot']} resamples of the 2,000 test processes). k = {cfg['costs']['alert_budget_frac']:.0%} of the test block.</p>
{figs['pr_curve']}
{figs['calibration']}
{t_cal[0]}
<h3>Cost-sensitive operating point (costs from config: missed failure {cfg['costs']['missed_failure']:,.0f}, inspection {cfg['costs']['inspection']:,.0f}; illustrative units)</h3>
{t_cost[0]}
<p class=src>Threshold chosen on the calibration block by minimising realised cost; Bayes threshold for calibrated p = {dg['bayes_threshold']:.3f}.</p>
<h3>Metrics by product type</h3>{t_seg[0]}
<p class=src>No H-type failure occurs in the test block, so H ranking metrics are undefined.</p>
{figs['failure_modes']}
{t_fm[0]}
<h2>3. Remaining useful life (C-MAPSS FD001)</h2>
<p>{cm['split']['train_engines']} training / {cm['split']['validation_engines']} validation engines (overlap {cm['split']['overlap']}); target RUL capped at {cfg['cmapss']['rul_cap']} (piecewise linear);
{cm['n_features']} trailing-window features from {len(cm['sensors_kept'])} sensors (dropped near-constant: {', '.join(cm['sensors_dropped'])}).
Test = the 100 official truncated engines scored at their last cycle against RUL_FD001.</p>
{t_cm[0]}
<p class=src>Event level on validation engines: alert when predicted RUL &le; {cfg['cmapss']['alert_rul']}; false alarm = alert while true RUL &gt; {cfg['cmapss']['false_alarm_rul']}. Test RMSE CI: bootstrap over engines.</p>
{figs['lead_time']}
{figs['rul_scatter']}
<h2>4. Survival analysis (engine lifetimes)</h2>{t_sv[0]}
{figs['survival']}
<h2>5. Production path (shadow mode, simulated telemetry)</h2>
<p>{pr['devices']} devices x {pr['steps']} steps, {pr['raw_events']:,} raw events, {pr['true_failures']:,} simulated failures ({pr['failures_per_step']} per step against a queue capacity of {pr['budget_per_step']} per step).
Alerts: {pr['alerts_raw']:,} raw, {pr['alerts_deduplicated']:,} after dedup by device/episode ({pr['alerts_suppressed']:,} suppressed). Queue: {q}.
Inspection precision {_f(pr['inspection_precision'])}; max inspections in any step = {pr['max_inspections_per_step']} (budget {pr['budget_per_step']}).
Labels resolved {pr['labels_resolved']:,}, pending {pr['labels_pending']:,} (inside the label delay).</p>
{t_ing[0]}<h3>Monitoring before/after the injected torque drift</h3>{t_mon[0]}
<p>Canary: release <code>{html.escape(str(can.get('version')))}</code> ({html.escape(str(can.get('bug')))}) gave ECE {_f(can.get('ece'), 3)}, PR-AUC {_f(can.get('pr_auc'))};
monitoring action <b class=fail>{html.escape(str(can.get('action')))}</b>; registry rolled back to <b>{html.escape(str(can.get('rolled_back_to')))}</b>.</p>
<p class=src>The capacity shortfall is a property of the simulator (AI4I-like failure rates of several % per process); it shows why budget sizing is a decision in its own right.</p>
<h2>Limitations</h2><ul><li>AI4I 2020 is a synthetic dataset generated from published rules; C-MAPSS is simulated; the telemetry stream is simulated. No result here is validated against real equipment or safety requirements.</li>
<li>Test sets are small (39 failures; 100 test engines; 20 validation engines): read intervals, not point estimates.</li>
<li>Costs are illustrative configuration values, not observed money; savings are not realised impact.</li></ul>
</body></html>"""
    (run_dir / "report.html").write_text(page, encoding="utf-8")

    md = [f"# Predictive maintenance report - run `{result['run_id']}`", "",
          f"Data: {result['data_source']} (AI4I 2020 synthetic in origin; C-MAPSS FD001 simulated).", "",
          "## What this means", ""] + [f"- {m}" for m in meaning] + [
          "", "## Cleaning log", "", t_clean[1], "", "## AI4I classifier", "", t_models[1], "",
          "![PR curve](pr_curve.png)", "", "![Calibration](calibration.png)", "", t_cal[1], "",
          "### Costs (illustrative)", "", t_cost[1], "", "### By product type", "", t_seg[1], "",
          "### Failure modes", "", t_fm[1], "", "![Failure modes](failure_modes.png)", "",
          "## C-MAPSS RUL", "", t_cm[1], "", "![Lead time](lead_time.png)", "", "![RUL](rul_scatter.png)", "",
          "## Survival", "", t_sv[1], "", "![Survival](survival.png)", "",
          "## Production (shadow mode)", "", t_ing[1], "", t_mon[1], "",
          f"Canary `{can.get('version')}`: action {can.get('action')}, rolled back to {can.get('rolled_back_to')}."]
    (run_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
