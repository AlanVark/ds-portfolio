"""Self-contained HTML + Markdown report (charts embedded as base64 PNG, greys + one blue highlight)."""
from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, GREY, LIGHT, BLUE, RED = "#111111", "#6B7280", "#D9D9D6", "#0066FF", "#E2231A"
MID = "#A3A3A3"
NICE = {"recency_baseline": "Recency rule (baseline)", "logistic_irls": "Logistic L2 (IRLS)",
        "random_forest": "Random forest", "hist_gbm": "Histogram GBM", "risk": "Target by risk",
        "t_learner": "T-learner uplift", "x_learner": "X-learner uplift", "random": "Random"}


def _fig(w: float = 7.5, h: float = 3.4):
    fig, ax = plt.subplots(figsize=(w, h), dpi=130)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=GREY, labelsize=8)
    return fig, ax


def _png(fig) -> bytes:
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _f(v, nd: int = 3) -> str:
    if v is None:
        return "n/a"
    try:
        return f"{v:,.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def _pct(v, nd: int = 1) -> str:
    return "n/a" if v is None else f"{100 * v:.{nd}f}%"


def chart_snapshots(r: dict) -> bytes:
    rows = r["snapshots"]["by_snapshot"]
    sp = r["snapshots"]["split"]
    fig, ax = _fig()
    x = list(range(len(rows)))
    colors = [BLUE if d["asof_str"] in sp["test"] else (INK if d["asof_str"] in sp["calib"]
              else (LIGHT if d["asof_str"] in sp["purged"] else GREY)) for d in rows]
    ax.bar(x, [d["churn_rate"] for d in rows], color=colors, width=0.7)
    ax.set_xticks(x[::2], [d["asof_str"][:7] for d in rows][::2], rotation=45, fontsize=7)
    ax.set_ylabel("90-day churn rate", fontsize=8)
    ax.set_title("Churn base rate moves with the season; grey=fit, black=calibration, blue=test, "
                 "pale=purged", fontsize=9, loc="left")
    return _png(fig)


def chart_topk(r: dict) -> bytes:
    tm = r["metrics"]["test"]
    names = [n for n in ("recency_baseline", "logistic_irls", "random_forest", "hist_gbm") if n in tm]
    fig, ax = _fig()
    fr = [t["frac"] for t in tm[names[0]]["top_k"]]
    width = 0.8 / len(names)
    for i, n in enumerate(names):
        vals = [t["lift"] for t in tm[n]["top_k"]]
        c = BLUE if n == r["champion"] else {"recency_baseline": LIGHT, "logistic_irls": MID}.get(n, GREY)
        ax.bar([j + i * width for j in range(len(fr))], vals, width=width, color=c, label=NICE[n])
    ax.set_xticks([j + 0.4 - width / 2 for j in range(len(fr))], [f"top {int(f * 100)}%" for f in fr])
    ax.set_ylabel("lift over base churn rate", fontsize=8)
    ax.axhline(1, color=GREY, lw=0.6)
    ax.set_ylim(0.9, max(max(t["lift"] for t in tm[n]["top_k"]) for n in names) * 1.05)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ax.set_title(f"Learned models beat the recency rule on test; blue = champion ({NICE[r['champion']]}, "
                 "picked on calibration snapshots)", fontsize=9, loc="left")
    return _png(fig)


def chart_reliability(r: dict) -> bytes:
    rel = r["calibration"]["reliability"]
    fig, ax = _fig(5.2, 3.6)
    ax.plot([0, 1], [0, 1], color=LIGHT, lw=1)
    ax.plot([b["mean_pred"] for b in rel["raw"]], [b["observed"] for b in rel["raw"]], color=GREY,
            marker="o", ms=3, lw=1, label="raw (class-weighted)")
    ax.plot([b["mean_pred"] for b in rel["calibrated"]], [b["observed"] for b in rel["calibrated"]],
            color=BLUE, marker="o", ms=3, lw=1.6, label=f"{r['calibration']['chosen']} calibrated")
    ax.set_xlabel("predicted churn probability", fontsize=8)
    ax.set_ylabel("observed churn rate", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    tm = r["metrics"]["test"]
    ch = r["champion"]
    ax.set_title(f"Test ECE {tm[ch]['ece']:.3f} raw -> {tm[ch + '_calibrated']['ece']:.3f} calibrated; "
                 "residual gap = seasonal base-rate shift", fontsize=9, loc="left")
    return _png(fig)


def chart_value(r: dict) -> bytes:
    fig, ax = _fig()
    labels = {"random": "Random", "recency_baseline": "Recency rule", "risk_only": "Rank by P(churn) only",
              "expected_value": "Rank by P(churn) x value (policy)"}
    for k, c, lw, ls in (("random", LIGHT, 1, "-"), ("recency_baseline", MID, 1, "-"),
                         ("risk_only", GREY, 1.2, "--"), ("expected_value", BLUE, 1.8, "-")):
        cur = r["value_curves"][k]
        ax.plot([p["frac"] for p in cur], [p["net_value"] for p in cur], color=c, lw=lw, ls=ls,
                label=labels[k])
    ev = r["value_curves"]["expected_value"]
    best = max(ev, key=lambda p: p["net_value"])
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xlabel("share of test customer-snapshots targeted", fontsize=8)
    ax.set_ylabel("illustrative net value (GBP)", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    ax.axvline(best["frac"], color=BLUE, lw=0.6, ls=":")
    ax.set_title(f"ILLUSTRATIVE: risk alone targets low-value churners; value-weighted ranking peaks at "
                 f"{best['frac']:.0%}", fontsize=9, loc="left")
    return _png(fig)


def chart_qini(r: dict) -> bytes:
    q = r["uplift"]["qini"]
    fig, ax = _fig()
    styles = (("random", LIGHT, 1), ("risk", GREY, 1.2), ("t_learner", INK, 1), ("x_learner", BLUE, 1.8))
    for k, c, lw in styles:
        ax.plot(q[k]["frac"], q[k]["qini"], color=c, lw=lw, label=NICE[k],
                ls="--" if k == "t_learner" else "-")
    ax.set_xlabel("share of randomized holdout targeted", fontsize=8)
    ax.set_ylabel("incremental visits (Qini)", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Targeting the 'least likely to visit' misses the people the email moves", fontsize=9,
                 loc="left")
    return _png(fig)


def chart_decile(r: dict) -> bytes:
    d = r["uplift"]["uplift_by_risk_decile"]
    fig, ax = _fig()
    ax.bar([x["risk_decile"] for x in d], [x["uplift"] for x in d], color=GREY, width=0.7)
    ax.bar([d[0]["risk_decile"]], [d[0]["uplift"]], color=BLUE, width=0.7)
    ax.set_xlabel("risk decile (1 = least likely to visit without email)", fontsize=8)
    ax.set_ylabel("measured uplift in visit rate", fontsize=8)
    ax.set_title("Measured email effect is not highest among the highest-risk customers", fontsize=9,
                 loc="left")
    return _png(fig)


def chart_shap(r: dict, key: str = "gbm") -> bytes:
    imp = r["explain"][key][:10][::-1]
    fig, ax = _fig(6.5, 3.6)
    ax.barh([i["feature"] for i in imp], [i["mean_abs_shap"] for i in imp], color=GREY)
    ax.barh([imp[-1]["feature"]], [imp[-1]["mean_abs_shap"]], color=BLUE)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_xlabel("mean |SHAP| (log-odds)", fontsize=8)
    who = "GBM, permutation Shapley" if key == "gbm" else "logistic, exact linear SHAP"
    ax.set_title(f"{who}: {imp[-1]['feature']} moves the score most (association, not cause)", fontsize=9,
                 loc="left")
    return _png(fig)


def chart_drift(r: dict) -> bytes:
    f = r["monitoring"]["features"][:10][::-1]
    fig, ax = _fig(6.5, 3.6)
    col = [RED if x["status"] == "alert" else (BLUE if x["status"] == "warn" else GREY) for x in f]
    ax.barh([x["feature"] for x in f], [x["psi"] for x in f], color=col)
    ax.axvline(r["config"]["monitoring"]["psi_warn"], color=GREY, lw=0.6, ls="--")
    ax.axvline(r["config"]["monitoring"]["psi_alert"], color=RED, lw=0.6, ls="--")
    ax.tick_params(axis="y", labelsize=7)
    ax.set_xlabel("PSI vs training snapshots", fontsize=8)
    ax.set_title(f"Scoring cohort drift: {r['monitoring']['n_feature_alert']} alert, "
                 f"{r['monitoring']['n_feature_warn']} warn", fontsize=9, loc="left")
    return _png(fig)


def _table(headers: list[str], rows: list[list], num_from: int = 1) -> str:
    th = "".join(f"<th{' class=num' if i >= num_from else ''}>{html.escape(h)}</th>"
                 for i, h in enumerate(headers))
    body = "".join("<tr>" + "".join(f"<td{' class=num' if i >= num_from else ''}>{html.escape(str(c))}</td>"
                                    for i, c in enumerate(row)) + "</tr>" for row in rows)
    return f"<table><tr>{th}</tr>{body}</table>"


def _md_table(headers: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def model_rows(r: dict) -> list[list]:
    tm, bs = r["metrics"]["test"], r["metrics"]["bootstrap"]["metrics"]
    rows = []
    for n, m in tm.items():
        base = n.replace("_calibrated", "")
        ci = bs.get(n, {}).get("roc_auc")
        t10 = next(t for t in m["top_k"] if abs(t["frac"] - 0.1) < 1e-9) if any(
            abs(t["frac"] - 0.1) < 1e-9 for t in m["top_k"]) else m["top_k"][0]
        label = NICE.get(base, base) + (" + calibration" if n.endswith("_calibrated") else "")
        rows.append([label, _f(m["roc_auc"]) + (f" [{_f(ci['ci_low'])}, {_f(ci['ci_high'])}]" if ci else ""),
                     _f(m["pr_auc"]), _pct(t10["precision"]), _f(t10["lift"], 2), _f(m["brier"]),
                     _f(m["ece"])])
    return rows


def write_report(r: dict, run_dir: Path, charts: bool = True) -> None:
    """Write report.html, report.md and the PNG charts into run_dir."""
    makers = {"snapshots": chart_snapshots, "topk": chart_topk, "reliability": chart_reliability,
              "value": chart_value, "shap_gbm": lambda x: chart_shap(x, "gbm"),
              "shap_lr": lambda x: chart_shap(x, "logistic"), "drift": chart_drift}
    if r.get("uplift"):
        makers.update({"qini": chart_qini, "uplift_decile": chart_decile})
    imgs = {}
    if charts:
        for k, fn in makers.items():
            b = fn(r)
            (run_dir / f"{k}.png").write_bytes(b)
            imgs[k] = base64.b64encode(b).decode()

    def img(k: str, src: str) -> str:
        if k not in imgs:
            return ""
        return (f'<img alt="{k}" src="data:image/png;base64,{imgs[k]}"><br>'
                f"<small>Source: {html.escape(src)}, "
                f"run {r['run_id']}.</small>")

    cs, cl = r["cleaning"]["summary"], r["cleaning"]["log"]
    champ = r["champion"]
    tm = r["metrics"]["test"]
    cal = tm[f"{champ}_calibrated"]
    diff = r["metrics"]["bootstrap"]["diff_vs_first"].get(champ, {}).get("roc_auc", {})
    grp = r["metrics"]["grouped"]
    sc, mon, ex = r["scoring"], r["monitoring"], r["experiment"]
    up = r.get("uplift")
    clean_rows = [[c["step"], c["rule"], c["action"], f"{c['rows_in']:,}", f"{c['rows_affected']:,}",
                   f"{c['rows_out']:,}", f"{c['gross_value_affected']:,.0f}"] for c in cl]
    clean_head = ["#", "Rule", "Action", "Rows in", "Affected", "Rows out", "Gross value affected"]
    mhead = ["Model (test snapshots)", "ROC-AUC [95% CI]", "PR-AUC", "Top-10% precision", "Top-10% lift",
             "Brier", "ECE"]
    mrows = model_rows(r)
    coh_rows = [[c["cohort"], c["value"], f"{c['n']:,}", _pct(c["mean_pred"]), _pct(c["observed"]),
                 _f(c["brier"]), _f(c["ece"]), _f(c.get("roc_auc"))] for c in r["calibration"]["by_cohort"]]
    coh_head = ["Cohort", "Value", "n", "Mean predicted", "Observed", "Brier", "ECE", "ROC-AUC"]
    grp_rows = [["Temporal split (customers may recur)", _f(grp["champion_temporal_same_rows"]["roc_auc"]),
                 _f(grp["champion_temporal_same_rows"]["pr_auc"])],
                ["Temporal + customer-grouped (unseen customers)", _f(grp["champion_grouped"]["roc_auc"]),
                 _f(grp["champion_grouped"]["pr_auc"])],
                ["Recency baseline, grouped", _f(grp["baseline_grouped"]["roc_auc"]),
                 _f(grp["baseline_grouped"]["pr_auc"])]]
    drift_rows = [[d["feature"], _f(d["psi"]), d["status"]] for d in mon["features"][:8]]
    sel_rows = [[s["group"], f"{s['n_scored']:,}", _pct(s["selection_rate"]), _pct(s["mean_p_churn"])]
                for s in sc["selection_by_group"]]
    headline = (f"{NICE[champ]} (champion on calibration snapshots by {r['champion_metric']}) reaches test "
                f"ROC-AUC {_f(tm[champ]['roc_auc'])} vs {_f(tm['recency_baseline']['roc_auc'])} "
                "for the recency "
                f"rule (paired difference {_f(diff.get('mean'))}, 95% CI [{_f(diff.get('ci_low'))}, "
                f"{_f(diff.get('ci_high'))}]); calibrated ECE {_f(cal['ece'])}.")
    up_html, up_md = "", []
    if up:
        pol = up["policy"]["policies"]
        prow = [[NICE[k], _f(v["uplift_in_targeted"] * 1000, 1), f"[{_f(v['ci_low'] * 1000, 1)}, "
                 f"{_f(v['ci_high'] * 1000, 1)}]", _f(v["incremental_for_population"], 0),
                 (f"{_f(v['diff_vs_risk']['mean'] * 1000, 1)} [{_f(v['diff_vs_risk']['ci_low'] * 1000, 1)}, "
                  f"{_f(v['diff_vs_risk']['ci_high'] * 1000, 1)}]") if "diff_vs_risk" in v else "-",
                 _f(up["qini"][k]["qini_coefficient"] * 1000, 2)] for k, v in pol.items()]
        phead = ["Policy (budget " + _pct(up["policy"]["budget_frac"], 0) + ")", "Incremental visits / 1,000",
                 "95% CI", f"Incremental, population {up['policy']['population']:,}", "vs risk / 1,000",
                 "Qini coef x1000"]
        rv = up["risk_vs_uplift"]
        up_text = (f"Hillstrom randomized email test ({up['arms'][0]} vs {up['arms'][1]}, outcome "
                   f"{up['outcome']}): ATE on holdout {_pct(up['ate_holdout'], 2)}. Rank correlation between "
                   f"risk and X-learner uplift: {_f(rv['spearman'])}; the two top-"
                   f"{_pct(up['policy']['budget_frac'], 0)} sets share {_pct(rv['top_set_overlap'], 0)} of "
                   "customers. Target-all would yield "
                   f"{_f(up['policy']['target_all_incremental'], 0)} incremental "
                   f"visits but needs {1 / up['policy']['budget_frac']:.0f}x the contact budget.")
        up_html = (f"<h2>Uplift is a different question from risk (Hillstrom, randomized)</h2>"
                   f"<p>{html.escape(up_text)}</p>{_table(phead, prow)}{img('qini', 'Hillstrom holdout')}"
                   f"{img('uplift_decile', 'Hillstrom holdout')}"
                   "<p><small>Hillstrom is a separate public experiment. It is never used as churn "
                   "labels; it "
                   "shows why the churn model alone cannot pick who to treat.</small></p>")
        up_md = ["", "## Uplift (Hillstrom, randomized; separate from churn)", "", up_text, ""] + _md_table(
            phead, prow) + ["", "![Qini](qini.png)", "![Uplift by risk decile](uplift_decile.png)"]
    d = ex["design"]
    exp_text = (f"Holdout test of the offer among targeted customers: baseline churn {_pct(d['p_control'])}, "
                f"relative MDE {_pct(ex['relative_mde'], 0)} -> {_pct(d['p_treatment'])}; "
                f"alpha {d['alpha']}, "
                f"power {d['power']}, holdout share {_pct(1 - d['treat_share'], 0)}: n = {d['n_total']:,} "
                f"({d['n_treatment']:,} offer / {d['n_control']:,} holdout). "
                f"One wave of {ex['per_wave_available']:,}"
                f" gives power {_pct(ex['power_one_wave'], 0)}; {ex['waves_needed']} waves needed. "
                f"A single wave can only detect a {_pct(ex.get('mde_one_wave'), 0)} relative reduction.")
    guard = "".join(f"<li>{html.escape(g['metric'])}: {html.escape(g['rule'])}</li>"
                    for g in ex["guardrails"])
    alerts = "".join(f"<li class=bad>{html.escape(a)}</li>" for a in mon["alerts"]) or "<li>none</li>"
    page = f"""<!DOCTYPE html><html lang=en><head><meta charset=UTF-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Churn decision engine report {r['run_id']}</title>
<style>body{{font:15px/1.5 Archivo,Arial,system-ui,sans-serif;color:{INK};max-width:960px;
margin:40px auto;padding:0 20px}}
h1{{font-size:clamp(24px,4vw,36px);margin:0 0 4px}}
h2{{font-size:19px;margin:34px 0 8px;border-top:1px solid {LIGHT};padding-top:14px}}
.dec{{border-left:4px solid {BLUE};padding:8px 14px;margin:20px 0}}.bad{{color:{RED}}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}}
td,th{{border-bottom:1px solid {LIGHT};padding:5px 7px;text-align:left}}
.num{{text-align:right;font-family:'IBM Plex Mono',Consolas,monospace;font-variant-numeric:tabular-nums}}
img{{max-width:100%;margin-top:10px}}small{{color:{GREY}}}</style></head><body>
<h1>Churn decision engine</h1><small>run {r['run_id']} - {r['created_at']} - v{r['package_version']} -
{html.escape(r.get('data_label') or '')}</small>
<div class=dec><b>Who gets a retention offer under a budget of
{r['config']['decision']['budget_offers']:,}?</b><br>
{html.escape(headline)}<br>Proposed wave {html.escape(sc['wave_id'])}: {sc['n_offer']:,} offers +
{sc['n_holdout']:,} random holdout,
status <b>{sc['status']}</b>. Risk ranking decides who is <i>likely to leave</i>; it does not show who
will <i>respond</i>.</div>
<h2>1. Data cleaning (UCI Online Retail II)</h2>
<p>{cs['raw_rows']:,} raw rows -> {cs['clean_purchase_lines']:,} purchase lines, {cs['invoices']:,} invoices,
{cs['customers']:,} pseudonymised customers ({cs['date_min'][:10]} to {cs['date_max'][:10]}).
{cs['rows_without_customer_id_excluded']:,} rows without a customer id are excluded from customer
modelling.</p>
{_table(clean_head, clean_rows, 3)}
<p><small>Rules: {html.escape('; '.join(c['rule'] + ': ' + c['note'] for c in cl))}</small></p>
<h2>2. Snapshots, labels and split</h2>
<p>{len(r['snapshots']['all'])} monthly as-of dates with a fully observed 90-day window. Fit:
{', '.join(r['snapshots']['split']['fit'][:1])} ...
{r['snapshots']['split']['fit'][-1]}; calibration: {', '.join(r['snapshots']['split']['calib'])}; test:
{', '.join(r['snapshots']['split']['test'])};
purged (label window overlaps the next block): {', '.join(r['snapshots']['split']['purged'])}. Rows:
{r['snapshots']['rows']}.
{_pct(r['leakage_checks']['test_rows_from_recurring_customers'], 0)} of test rows belong to customers
also seen in fit snapshots.</p>
{img('snapshots', 'cleaned Online Retail II snapshots')}
<h2>3. Risk models on held-out test snapshots</h2>
{_table(mhead, mrows)}
<p><small>CIs: customer-cluster bootstrap ({r['metrics']['bootstrap']['n_boot']} draws,
{r['metrics']['bootstrap']['n_clusters']:,} customers).
Class weights: {r['config']['models']['class_weight']}. Calibrator chosen by cross-fitted Brier on
calibration snapshots: {r['calibration']['chosen']}.</small></p>
{img('topk', 'test snapshots')}
<h3>Customer-grouped variant</h3>{_table(['Evaluation', 'ROC-AUC', 'PR-AUC'], grp_rows)}
<p><small>{grp['n_test_rows']:,} test rows from customers never seen in training
({grp['overlap_customers']} overlapping customers).</small></p>
<h2>4. Calibration by cohort</h2>{img('reliability', 'test snapshots')}{_table(coh_head, coh_rows, 2)}
<h2>5. Explanations (not causal)</h2>
<p>Champion ({NICE[champ]}): {html.escape(r['explain']['champion_method'])}. GBM:
{html.escape(r['explain']['gbm_method'])};
efficiency check max |sum(phi)+base-f(x)| = {r['explain']['gbm_efficiency_max_abs_error']:.1e} (GBM),
{r['explain']['efficiency_max_abs_error']:.1e} (champion).
The estimator is unit-tested against a model with known additive structure.
{html.escape(r['explain']['note'])}</p>
{img('shap_gbm', 'test sample')}{img('shap_lr', 'test sample')}
<h2>6. Decision value curve (illustrative assumptions)</h2>
<p>Save rate {r['config']['decision']['assumed_save_rate']}, offer cost
{r['config']['decision']['cost_per_offer']} GBP, margin {r['config']['decision']['margin_rate']}
of trailing 12-month spend. These are assumptions, not measurements; only an experiment can measure the
save rate.</p>{img('value', 'test snapshots, illustrative economics')}
{up_html}
<h2>Retention experiment design</h2><p>{html.escape(exp_text)}</p><ul>{guard}</ul>
<h2>Scoring, offers and monitoring</h2>
<p>Scored {sc['n_scored']:,} active customers as of {r['snapshots']['scoring_asof']} (mean P(churn)
{_pct(sc['mean_p_churn'])}).
Recommended {sc['n_recommended']:,}; illustrative expected net value
{sc['illustrative_expected_net_value']:,.0f} GBP. Nothing is sent until a named person approves the wave.</p>
{_table(['Country group', 'Scored', 'Selection rate', 'Mean P(churn)'], sel_rows)}
{img('drift', 'scoring cohort vs fit snapshots')}{_table(['Feature', 'PSI', 'Status'], drift_rows)}
<p>Score PSI {_f(mon['score_psi'])} ({mon['score_status']}); unknown-country rate
{_pct(mon['unknown_category_rate'], 2)}; staleness {_f(mon['staleness_days'], 1)} days.
Alerts:</p><ul>{alerts}</ul>
<h2>Limitations</h2><ul><li>Churn is defined by 90 days without an order; wholesale customers with long
cycles are mislabelled as churners.</li>
<li>Country is a proxy for protected traits and enters the model; selection rates by country group are
reviewed before each wave.</li>
<li>SHAP explains the model, not the customer. Reason codes are not treatment advice.</li>
<li>Hillstrom uplift is about a different business and outcome; it demonstrates the method and the
risk/uplift gap, not the retail save rate.</li>
<li>All money figures are illustrative assumptions.</li></ul>
</body></html>"""
    (run_dir / "report.html").write_text(page, encoding="utf-8")

    md = [f"# Churn decision engine - run `{r['run_id']}`", "", headline, "",
          f"Wave {sc['wave_id']}: {sc['n_offer']} offers + {sc['n_holdout']} holdout, "
          f"status **{sc['status']}**.", "",
          "## Cleaning log", ""] + _md_table(clean_head, clean_rows) + [
          "", "## Test metrics", ""] + _md_table(mhead, mrows) + [
          "", "## Customer-grouped variant", ""] + _md_table(["Evaluation", "ROC-AUC", "PR-AUC"],
                                                              grp_rows) + [
          "", "## Calibration by cohort", ""] + _md_table(coh_head, coh_rows) + up_md + [
          "", "## Experiment design", "", exp_text, "", "## Monitoring", ""] + _md_table(
          ["Feature", "PSI", "Status"], drift_rows) + ["", f"Alerts: {mon['alerts'] or 'none'}", "",
          "Money figures are illustrative assumptions. SHAP is not causal."]
    (run_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
