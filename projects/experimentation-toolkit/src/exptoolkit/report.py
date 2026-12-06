"""Self-contained HTML + Markdown reports (analysis run and validation suite), charts as base64 PNG."""
from __future__ import annotations

import base64
import html
import io
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, GREY, LIGHT, BLUE, RED = "#111111", "#6B7280", "#D9D9D6", "#0066FF", "#E2231A"
_CSS = (f"body{{font:15px/1.5 Archivo,Arial,system-ui,sans-serif;color:{INK};max-width:960px;margin:40px auto;"
        f"padding:0 20px}}h1{{font-size:clamp(24px,4vw,34px);margin:0 0 4px}}h2{{margin-top:32px;"
        f"border-top:1px solid {LIGHT};padding-top:16px}}.dec{{border-left:4px solid {BLUE};padding:8px 14px;"
        f"margin:20px 0}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border-bottom:1px "
        f"solid {LIGHT};padding:5px 8px;text-align:left;vertical-align:top}}.num{{text-align:right;"
        f"font-family:'IBM Plex Mono',Consolas,monospace;font-variant-numeric:tabular-nums}}img{{max-width:100%}}"
        f"small,.src{{color:{GREY};font-size:13px}}.fail{{color:{RED};font-weight:600}}.hi{{color:{BLUE};"
        f"font-weight:600}}")


def _rp_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    return buf.getvalue()


def _rp_axes(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, labelsize=8)


def _rp_f(v, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "n/a"
    return f"{v:,.{nd}f}"


def _rp_p(v) -> str:
    if v is None:
        return "n/a"
    return "<0.0001" if v < 1e-4 else f"{v:.4f}"


def _rp_table(headers: list[str], rows: list[list], num_cols: set | None = None) -> str:
    num_cols = num_cols or set()
    th = "".join(f"<th{' class=num' if i in num_cols else ''}>{html.escape(h)}</th>"
                 for i, h in enumerate(headers))
    body = "".join("<tr>" + "".join(f"<td{' class=num' if i in num_cols else ''}>{c}</td>"
                                    for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><tr>{th}</tr>{body}</table>"


def _rp_md_table(headers: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def _rp_img(png: bytes, alt: str) -> str:
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{base64.b64encode(png).decode()}">'


def _rp_page(title: str, body: str) -> str:
    return (f"<!DOCTYPE html><html lang=en><head><meta charset=UTF-8><meta name=viewport "
            f"content=\"width=device-width,initial-scale=1\"><title>{html.escape(title)}</title>"
            f"<style>{_CSS}</style></head><body>{body}</body></html>")


# ------------------------------------------------------------------------------------------ analysis
def effects_chart(result: dict) -> tuple[bytes, str]:
    """Forest plot of relative lifts; blue = significant after the multiplicity adjustment."""
    eff = [e for e in result["effects"] if e.get("relative_lift") is not None]
    n_sig = sum(1 for e in result["effects"] if e.get("significant_adjusted"))
    method = result["config"]["analysis"]["multiple_testing"].capitalize()
    title = f"{n_sig} of {len(result['effects'])} arm x metric effects remain significant after {method}"
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(eff) + 1.4))
    for i, e in enumerate(reversed(eff)):
        c = BLUE if e.get("significant_adjusted") else GREY
        ax.plot([100 * e["relative_ci_low"], 100 * e["relative_ci_high"]], [i, i], color=c, lw=2)
        ax.plot(100 * e["relative_lift"], i, "o", color=c, ms=5)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(eff)))
    ax.set_yticklabels([f"{e['arm']} - {e['metric']}" for e in reversed(eff)])
    ax.set_xlabel("Relative lift vs control, % (95% CI, unadjusted interval)")
    ax.set_title(title, fontsize=10, loc="left", color=INK)
    _rp_axes(ax)
    return _rp_png(fig), title


def segments_chart(result: dict) -> tuple[bytes, str] | None:
    """Absolute lift by segment for the first segment metric (exploratory)."""
    seg = result["segments"]
    if not seg.get("effects"):
        return None
    met = seg["effects"][0]["metric"]
    rows = [r for r in seg["effects"] if r["metric"] == met]
    inter = [i for i in seg["interactions"] if i["metric"] == met]
    ps = ", ".join(f"{i['arm']} p = {_rp_p(i['p_value'])}" for i in inter)
    title = f"{met} lift by {seg['column']} (exploratory; interaction tests: {ps})"
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.4))
    for i, r in enumerate(reversed(rows)):
        c = BLUE if r["q_bh"] < 0.05 else GREY
        ax.plot([100 * r["ci_low"], 100 * r["ci_high"]], [i, i], color=c, lw=2)
        ax.plot(100 * r["estimate"], i, "o", color=c, ms=5)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['arm']} - {r['segment']}" for r in reversed(rows)])
    ax.set_xlabel(f"Absolute lift in {met}, percentage points (95% CI)")
    ax.set_title(title, fontsize=9, loc="left", color=INK)
    _rp_axes(ax)
    return _rp_png(fig), title


def _rp_fmt_eff(v, mtype: str) -> str:
    if v is None:
        return "n/a"
    return f"{100 * v:+.2f} pp" if mtype == "binary" else f"{v:+.4f}"


def write_report(result: dict, run_dir: Path) -> None:
    """report.html + report.md + chart PNGs for one analysis run."""
    png, eff_title = effects_chart(result)
    (run_dir / "effects.png").write_bytes(png)
    seg_chart = segments_chart(result)
    if seg_chart:
        (run_dir / "segments.png").write_bytes(seg_chart[0])
    a = result["config"]["analysis"]
    srm = result["srm"]
    meth = a["multiple_testing"]
    src = (f"Source: {html.escape(result['data']['source'])}, run {result['run_id']}, "
           f"{result['data']['rows_clean']:,} customers after cleaning.")

    clean_rows = [[html.escape(c["rule"]), f"{c['rows']:,}", c["action"], html.escape(c["detail"])]
                  for c in result["cleaning_log"]]
    srm_rows = [[html.escape(arm), f"{o:,}", f"{100 * s:.2f}%", f"{100 * es:.2f}%"]
                for arm, o, s, es in zip(srm["arms"], srm["observed"], srm["observed_share"],
                                         srm["expected_share"])]
    eff_rows = []
    for e in result["effects"]:
        sig = e.get("significant_adjusted")
        eff_rows.append([html.escape(e["arm"]), e["metric"], e["test"],
                         _rp_f(e["mean_control"], 4), _rp_f(e["mean_treatment"], 4),
                         f"<span class={'hi' if sig else ''}>{_rp_fmt_eff(e['estimate'], e['metric_type'])}</span>",
                         f"[{_rp_fmt_eff(e['ci_low'], e['metric_type'])}, {_rp_fmt_eff(e['ci_high'], e['metric_type'])}]",
                         _rp_f(100 * e["relative_lift"], 1) + "%" if e.get("relative_lift") is not None else "n/a",
                         _rp_p(e["p_value"]), _rp_p(e["p_adjusted"]), _rp_p(e["p_bh"]),
                         "yes" if sig else "no"])
    cu_rows = [[html.escape(c["arm"]), c["metric"], _rp_f(c["unadjusted_estimate"]), _rp_f(c["estimate"]),
                f"[{_rp_f(c['ci_low'])}, {_rp_f(c['ci_high'])}]", _rp_f(c["unadjusted_se"], 5),
                _rp_f(c["adjusted_se"], 5), f"{100 * c['variance_reduction']:.2f}%", _rp_f(c["theta"], 5),
                _rp_f(c["ols_hc1_estimate"])] for c in result["cuped"]]
    ht_html = ""
    for h in result["heavy_tail"]:
        rows = [[html.escape(m["method"]), _rp_f(m["estimate"]),
                 "n/a" if m["ci_low"] is None else f"[{_rp_f(m['ci_low'])}, {_rp_f(m['ci_high'])}]",
                 _rp_p(m["p_value"]), html.escape("; ".join(m["warnings"]) or "-")] for m in h["methods"]]
        ht_html += (f"<h3>{html.escape(h['arm'])}: {h['metric']}</h3><p>{100 * h['share_nonzero']:.2f}% of "
                    f"customers (all arms) have non-zero {h['metric']}; the top 0.1% account for "
                    f"{100 * h['top_0_1pct_share_of_total']:.1f}% of the total.</p>"
                    + _rp_table(["Method", "Estimate", "95% CI", "p", "Warnings"], rows, {1, 2, 3}))
    seg = result["segments"]
    seg_rows = [[r["segment"], html.escape(r["arm"]), r["metric"], f"{r['n_treatment']:,}/{r['n_control']:,}",
                 _rp_fmt_eff(r["estimate"], "binary"),
                 f"[{_rp_fmt_eff(r['ci_low'], 'binary')}, {_rp_fmt_eff(r['ci_high'], 'binary')}]",
                 _rp_p(r["p_value"]), _rp_p(r["q_bh"])] for r in seg.get("effects", [])]
    int_rows = [[html.escape(i["arm"]), i["metric"], _rp_f(i["wald_chi2"], 2), str(i["df"]), _rp_p(i["p_value"])]
                for i in seg.get("interactions", [])]
    biz_rows = [[html.escape(b["arm"]), b["metric"], _rp_f(b["per_1000_customers"], 1),
                 f"[{_rp_f(b['ci_low'], 1)}, {_rp_f(b['ci_high'], 1)}]"] for b in result["business_impact"]]
    sel_rows = [[html.escape(s["arm"]), s["metric"], s["test"] or "REFUSED", s["status"],
                 html.escape("; ".join(s["rationale"])), html.escape("; ".join(s["warnings"]) or "-")]
                for s in result["selector"]]
    warns = "".join(f"<li>{html.escape(w)}</li>" for w in result["warnings"]) or "<li>none</li>"
    interp = "".join(f"<li>{html.escape(s)}</li>" for s in result["interpretation"])
    srm_cls = "fail" if srm["srm_detected"] else "hi"
    body = f"""<h1>Experiment readout: {html.escape(result['config']['experiment']['name'])}</h1>
<small>run {result['run_id']} - {result['created_at']} - exptoolkit v{result['package_version']}</small>
<div class=dec><b>What this means for the decision</b><ul>{interp}</ul></div>
<h2>1. Data cleaning</h2>{_rp_table(['Rule', 'Rows', 'Action', 'Detail'], clean_rows, {1})}
<h2>2. Sample ratio check</h2><p class={srm_cls}>chi-square = {_rp_f(srm['chi2'], 3)}, df = {srm['df']},
p = {_rp_p(srm['p_value'])}: {'MISMATCH - stop and investigate' if srm['srm_detected'] else 'no mismatch'}
(threshold p &lt; {srm['threshold']}).</p>{_rp_table(['Arm', 'n', 'Observed share', 'Planned share'], srm_rows, {1, 2, 3})}
<h2>3. Effects vs control ({meth} across arms x metrics)</h2>{_rp_img(png, eff_title)}
<p class=src>{src} Blue = significant after {meth}; grey = not significant (null results are shown, not hidden).</p>
{_rp_table(['Arm', 'Metric', 'Test', 'Control', 'Treatment', 'Effect', '95% CI', 'Rel. lift', 'p', f'p ({meth})', 'q (BH)', 'Sig.'], eff_rows, {3, 4, 5, 6, 7, 8, 9, 10})}
<p><small>Binary metrics: effects in percentage points. Spend: dollars per customer. CIs are unadjusted 95%
intervals; the adjusted p-values decide significance.</small></p>
<h2>4. CUPED with pre-period history</h2><p>The covariate <code>{html.escape(str(a['pre_covariate']))}</code>
is last-12-month spend measured <b>before</b> randomization, so it cannot be affected by the e-mail; theta is
estimated on the pooled sample without arm labels. OLS with HC1 SEs and the centred covariate is shown as a
cross-check (it is the same estimator up to theta being re-fit per comparison).</p>
{_rp_table(['Arm', 'Metric', 'Unadjusted', 'CUPED', 'CUPED 95% CI', 'SE raw', 'SE CUPED', 'Var. reduction', 'theta', 'OLS-HC1'], cu_rows, {2, 3, 4, 5, 6, 7, 8, 9})}
<h2>5. Heavy-tailed spend: robustness</h2>{ht_html}
<h2>6. Segment heterogeneity (exploratory)</h2>
{_rp_img(seg_chart[0], seg_chart[1]) if seg_chart else ''}<p><small>{html.escape(seg.get('caveat', ''))}</small></p>
{_rp_table(['Segment', 'Arm', 'Metric', 'n T/C', 'Effect', '95% CI', 'p', 'q (BH)'], seg_rows, {3, 4, 5, 6, 7})}
<h3>Interaction tests (is the effect different across segments?)</h3>
{_rp_table(['Arm', 'Metric', 'Wald chi2', 'df', 'p'], int_rows, {2, 3, 4})}
<h2>7. Business translation (per 1,000 customers e-mailed)</h2>
<p>Observed in this 2008 public dataset, two-week window; illustrative, not a forecast for another business.
Read the interval, not only the point: the lower end is what you can plan on with 97.5% confidence.</p>
{_rp_table(['Arm', 'Metric', 'Incremental per 1,000', '95% CI'], biz_rows, {2, 3})}
<h2>8. Test selection</h2>{_rp_table(['Arm', 'Metric', 'Test', 'Status', 'Rationale', 'Warnings'], sel_rows)}
<h2>Warnings</h2><ul>{warns}</ul>
<p><small>Results are immutable: this folder is keyed by a hash of the input data, config and package version.
Limitations: one historical campaign, two-week outcome window, no guardrail metrics (e.g. unsubscribes) in the data.</small></p>"""
    (run_dir / "report.html").write_text(_rp_page(f"Experiment readout {result['run_id']}", body),
                                         encoding="utf-8")

    md = [f"# Experiment readout - run `{result['run_id']}`", "", "## What this means", ""]
    md += [f"- {s}" for s in result["interpretation"]]
    md += ["", "## Cleaning log", ""] + _rp_md_table(["Rule", "Rows", "Action"], [
        [c["rule"], f"{c['rows']:,}", c["action"]] for c in result["cleaning_log"]])
    md += ["", f"## SRM: chi2 = {srm['chi2']:.3f}, p = {_rp_p(srm['p_value'])}", "",
           f"## Effects ({meth})", ""]
    md += _rp_md_table(["Arm", "Metric", "Effect", "95% CI", "p", f"p ({meth})"], [
        [e["arm"], e["metric"], _rp_fmt_eff(e["estimate"], e["metric_type"]),
         f"[{_rp_fmt_eff(e['ci_low'], e['metric_type'])}, {_rp_fmt_eff(e['ci_high'], e['metric_type'])}]",
         _rp_p(e["p_value"]), _rp_p(e["p_adjusted"])] for e in result["effects"]])
    md += ["", "![Effects](effects.png)", "", "## Warnings", ""] + [f"- {w}" for w in result["warnings"] or ["none"]]
    (run_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------------------- validation
def type1_chart(val: dict) -> tuple[bytes, str]:
    rows = val["type_one_error"]
    alpha = val["config"]["alpha"]
    bad = [r for r in rows if not r["valid_at_level"]]
    title = (f"Valid tests hold {alpha:.0%}; {len(bad)} naive analyses over-reject "
             f"(up to {100 * max((r['rate'] for r in bad), default=alpha):.0f}%)")
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(rows) + 1.4))
    for i, r in enumerate(reversed(rows)):
        c = RED if not r["valid_at_level"] else (BLUE if r["expected_valid"] else GREY)
        ax.barh(i, 100 * r["rate"], color=c, height=0.6)
        ax.errorbar(100 * r["rate"], i, xerr=200 * r["mc_se"], color=INK, lw=0.8, capsize=2)
    ax.axvline(100 * alpha, color=INK, lw=0.8, ls="--")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['test']}: {r['scenario']}"[:70] for r in reversed(rows)], fontsize=7)
    ax.set_xlabel("Rejection rate under the null, % (bars: +/- 2 Monte Carlo SE)")
    ax.set_title(title, fontsize=10, loc="left")
    _rp_axes(ax)
    return _rp_png(fig), title


def power_chart(val: dict) -> tuple[bytes, str]:
    rows = val["power"]
    gap = max(abs(r["rate"] - r["analytic"]) for r in rows)
    title = f"Simulated power tracks the analytic formula (max gap {100 * gap:.1f} pp)"
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, kind in zip(axes, ["continuous", "binary"]):
        rr = [r for r in rows if r["metric"] == kind]
        ns = [r["n_per_arm"] for r in rr]
        ax.plot(ns, [r["analytic"] for r in rr], color=GREY, lw=1.5, label="analytic")
        ax.errorbar(ns, [r["rate"] for r in rr], yerr=[2 * r["mc_se"] for r in rr], fmt="o", color=BLUE,
                    ms=4, label="simulated +/- 2 SE")
        ax.set_xscale("log")
        ax.set_xlabel("n per arm")
        ax.set_ylabel("power")
        lab = f"d = {rr[0]['effect']}" if kind == "continuous" else "10% -> 13%"
        ax.set_title(f"{kind} ({lab})", fontsize=9, loc="left")
        ax.legend(frameon=False, fontsize=7)
        _rp_axes(ax)
    fig.suptitle(title, fontsize=10, x=0.02, ha="left")
    return _rp_png(fig), title


def peeking_chart(val: dict) -> tuple[bytes, str]:
    rows = val["peeking"]
    k = [r["looks"] for r in rows]
    worst = rows[-1]
    title = (f"Peeking {worst['looks']} times inflates Type I error to "
             f"{100 * worst['naive_peeking']['rate']:.1f}%; alpha spending keeps "
             f"{100 * worst['alpha_spending']['rate']:.1f}%")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for key, c, lab in (("naive_peeking", RED, "stop at first |z| > 1.96"),
                        ("alpha_spending", BLUE, "O'Brien-Fleming alpha spending"),
                        ("fixed_horizon", GREY, "single final analysis")):
        ax.errorbar(k, [100 * r[key]["rate"] for r in rows], yerr=[200 * r[key]["mc_se"] for r in rows],
                    color=c, marker="o", ms=4, lw=1.5, label=lab)
    ax.axhline(100 * val["config"]["alpha"], color=INK, lw=0.8, ls="--")
    ax.set_xlabel("number of looks")
    ax.set_ylabel("Type I error, %")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(title, fontsize=10, loc="left")
    _rp_axes(ax)
    return _rp_png(fig), title


def _rp_bound(b) -> str:
    """z boundary as text; None/inf (no alpha spent at that look, cannot stop) shown as infinity."""
    return "inf" if b is None or not math.isfinite(b) else f"{b:.2f}"


def write_validation_report(val: dict, out_dir: Path) -> None:
    """validation_report.html + validation_report.md + PNG charts."""
    charts = [("type1.png", type1_chart(val)), ("power.png", power_chart(val)), ("peeking.png", peeking_chart(val))]
    for name, (png, _) in charts:
        (out_dir / name).write_bytes(png)
    src = f"Source: exptoolkit validation {val['validation_id']}, seeds in validation.json."
    t1 = [[html.escape(r["test"]), html.escape(r["scenario"]), f"{r['reps']:,}", f"{100 * r['rate']:.2f}%",
           f"{100 * r['mc_se']:.2f}", "valid" if r["expected_valid"] else "naive",
           "<span class=fail>over-rejects</span>" if not r["valid_at_level"] else "holds alpha"]
          for r in val["type_one_error"]]
    pw = [[r["metric"], f"{r['n_per_arm']:,}", f"{100 * r['analytic']:.1f}%", f"{100 * r['rate']:.1f}%",
           f"{100 * r['mc_se']:.1f}"] for r in val["power"]]
    cu = val["cuped"]
    pk = [[str(r["looks"]), f"{100 * r['naive_peeking']['rate']:.2f}%", f"{100 * r['fixed_horizon']['rate']:.2f}%",
           f"{100 * r['alpha_spending']['rate']:.2f}%", ", ".join(_rp_bound(b) for b in r["bounds"][:6])
           + (" ..." if len(r["bounds"]) > 6 else "")] for r in val["peeking"]]
    sr = val["srm"]
    mi = val["missingness"]
    mi_table = _rp_table(["Mechanism", "Bias", "MC SE", "95% CI coverage"],
                         [[html.escape(m["mechanism"]), _rp_f(m["bias"]), _rp_f(m["bias_mc_se"]),
                           f"{100 * m['ci_coverage']['rate']:.1f}%"] for m in mi], {1, 2, 3})
    mu = val["multiplicity"]
    body = f"""<h1>Validation suite: are the tests calibrated?</h1>
<small>validation {val['validation_id']} - exptoolkit v{val['package_version']} - reps {val['config']['reps']:,}</small>
<div class=dec>{val['summary']['valid_tests_at_level']} of {val['summary']['valid_tests_total']} valid tests hold the
{val['config']['alpha']:.0%} level under the null; {val['summary']['naive_analyses_over_rejecting']} of
{val['summary']['naive_analyses_total']} deliberately naive analyses over-reject.</div>
<h2>1. Type I error under the null</h2>{_rp_img(charts[0][1][0], charts[0][1][1])}<p class=src>{src}</p>
{_rp_table(['Test', 'Scenario', 'Reps', 'Rejection rate', 'MC SE (pp)', 'Kind', 'Verdict'], t1, {2, 3, 4})}
<h2>2. Power: simulation vs analytic</h2>{_rp_img(charts[1][1][0], charts[1][1][1])}
{_rp_table(['Metric', 'n per arm', 'Analytic', 'Simulated', 'MC SE (pp)'], pw, {1, 2, 3, 4})}
<h2>3. CUPED variance reduction</h2><p>rho = {cu['rho']}: theory rho^2 = {100 * cu['theory_variance_reduction']:.1f}%;
measured reduction in the variance of the effect estimate across {cu['reps']} replicates =
{100 * cu['measured_variance_reduction']:.1f}%; bias {_rp_f(cu['bias_cuped'])} (MC SE {_rp_f(cu['bias_cuped_mc_se'])});
power {100 * cu['power_unadjusted']['rate']:.1f}% unadjusted vs {100 * cu['power_cuped']['rate']:.1f}% with CUPED.</p>
<h2>4. Sequential peeking</h2>{_rp_img(charts[2][1][0], charts[2][1][1])}
{_rp_table(['Looks', 'Naive peeking', 'Fixed horizon', 'OBF spending', 'z boundaries'], pk, {1, 2, 3})}
<h2>5. Sample ratio mismatch check</h2><p>False-alarm rate on healthy 50/50 assignment (n = 20,000):
{100 * sr['false_alarm']['rate']:.2f}% (threshold p &lt; 0.001). Detection of a 1% logging loss in one arm at
n = {sr['detection_1pct_loss']['n_total']:,}: {100 * sr['detection_1pct_loss']['rate']:.1f}%.</p>
<h2>6. Missing outcomes</h2>{mi_table}
<h2>7. Multiple endpoints</h2><p>{mu['k']} correlated null endpoints: family-wise error
{100 * mu['fwer_all_null']['none']['rate']:.1f}% unadjusted, {100 * mu['fwer_all_null']['bonferroni']['rate']:.1f}%
Bonferroni, {100 * mu['fwer_all_null']['holm']['rate']:.1f}% Holm. With 5 true effects, BH false discovery
proportion {100 * mu['bh_fdr_5_true_effects']:.1f}% (MC SE {100 * mu['bh_fdr_mc_se']:.1f}), average power
{100 * mu['average_power_bh']:.1f}% (BH) vs {100 * mu['average_power_holm']:.1f}% (Holm).</p>
<p><small>All numbers are Monte Carlo estimates from the stated seeds; a different seed moves them within their
MC SE. Simulated data only.</small></p>"""
    (out_dir / "validation_report.html").write_text(_rp_page("exptoolkit validation", body), encoding="utf-8")
    md = [f"# Validation `{val['validation_id']}`", "", "## Type I error", ""]
    md += _rp_md_table(["Test", "Scenario", "Reps", "Rate", "MC SE", "Kind", "Holds alpha"], [
        [r["test"], r["scenario"], r["reps"], f"{100 * r['rate']:.2f}%", f"{100 * r['mc_se']:.2f} pp",
         "valid" if r["expected_valid"] else "naive", "yes" if r["valid_at_level"] else "NO"]
        for r in val["type_one_error"]])
    md += ["", "## Power", ""] + _rp_md_table(["Metric", "n/arm", "Analytic", "Simulated", "MC SE"], [
        [r["metric"], r["n_per_arm"], f"{100 * r['analytic']:.1f}%", f"{100 * r['rate']:.1f}%",
         f"{100 * r['mc_se']:.1f} pp"] for r in val["power"]])
    md += ["", "## Peeking", ""] + _rp_md_table(["Looks", "Naive", "Fixed", "OBF"], [
        [r["looks"], f"{100 * r['naive_peeking']['rate']:.2f}%", f"{100 * r['fixed_horizon']['rate']:.2f}%",
         f"{100 * r['alpha_spending']['rate']:.2f}%"] for r in val["peeking"]])
    md += ["", f"CUPED: theory {100 * cu['theory_variance_reduction']:.1f}%, measured "
           f"{100 * cu['measured_variance_reduction']:.1f}%.", ""]
    md += ["![Type I](type1.png)", "", "![Power](power.png)", "", "![Peeking](peeking.png)"]
    (out_dir / "validation_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
