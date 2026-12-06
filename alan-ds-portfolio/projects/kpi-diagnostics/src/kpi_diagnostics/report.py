"""Self-contained HTML + Markdown report: waterfall, Simpson view, drill-down, evidence ranking."""
from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, GREY, LIGHT, BLUE, RED = "#111111", "#6B7280", "#D9D9D6", "#0066FF", "#E2231A"
LABELS = {"site_mix": "Site mix", "route_mix": "Route mix", "rate_labor": "Labor rate",
          "rate_fuel": "Fuel rate", "rate_fleet": "Fleet rate", "rate_other": "Other rate",
          "zero_volume": "Zero-volume cost", "base": "Base", "comparison": "Comparison"}


def _style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GREY)
    ax.spines["bottom"].set_color(GREY)
    ax.tick_params(colors=INK, labelsize=8)


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    return buf.getvalue()


def waterfall_png(result: dict) -> bytes:
    steps = result["waterfall"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    big = max((s for s in steps if s["kind"] == "step"), key=lambda s: abs(s["value"]))["label"]
    prev = steps[0]["value"]
    for i, s in enumerate(steps):
        if s["kind"] == "total":
            ax.bar(i, s["value"], color=INK, width=0.6)
            ax.text(i, s["value"], f"{s['value']:.3f}", ha="center", va="bottom", fontsize=7)
            prev = s["value"]
            continue
        lo = min(prev, s["cumulative"])
        ax.bar(i, abs(s["value"]), bottom=lo, color=BLUE if s["label"] == big else GREY, width=0.6)
        ax.text(i, max(prev, s["cumulative"]), f"{s['value']:+.3f}", ha="center", va="bottom", fontsize=7)
        prev = s["cumulative"]
    vals = [s["cumulative"] for s in steps]
    ax.set_ylim(min(vals) * 0.97, max(vals) * 1.02)
    ax.set_xticks(range(len(steps)), [LABELS.get(s["label"], s["label"]).replace(" ", "\n")
                                      for s in steps], fontsize=7)
    ax.set_ylabel("$ per package")
    _style(ax)
    return _png(fig)


def simpson_png(result: dict) -> bytes:
    sp = result["simpson"]
    g = sorted(sp["groups"], key=lambda r: r["rate_base"])
    fig, ax = plt.subplots(figsize=(8, 3.0))
    y = np.arange(len(g) + 1)
    for i, r in enumerate(g):
        ax.plot([r["rate_base"], r["rate_comparison"]], [i, i], color=GREY, lw=1.5)
        ax.scatter([r["rate_base"]], [i], color=GREY, s=18, zorder=3)
        ax.scatter([r["rate_comparison"]], [i], color=INK, s=18, zorder=3)
        ax.text(r["rate_comparison"], i + 0.2, f"{r['change']:+.3f}  (share {r['share_base']:.0%} -> "
                f"{r['share_comparison']:.0%})", fontsize=7, color=INK)
    h = result["headline"]
    ax.plot([h["value_base"], h["value_comparison"]], [len(g), len(g)], color=BLUE, lw=2)
    ax.scatter([h["value_comparison"]], [len(g)], color=BLUE, s=24, zorder=3)
    ax.text(h["value_comparison"], len(g) + 0.2, f"total {h['change']:+.3f}", fontsize=7, color=BLUE)
    ax.set_yticks(y, [r["group"] for r in g] + ["TOTAL"], fontsize=8)
    ax.set_xlabel("$ per package (grey = base, black = comparison)")
    _style(ax)
    return _png(fig)


def drilldown_png(drill: pd.DataFrame, n: int = 10) -> bytes:
    d = drill.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    lab = d["site_id"] + " " + d["route_type"]
    ax.barh(lab, d["mix_contribution"], color=GREY, label="mix")
    ax.barh(lab, d["rate_contribution"], left=np.where(d["rate_contribution"] * d["mix_contribution"] > 0,
                                                       d["mix_contribution"], 0), color=BLUE, label="rate")
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_xlabel("contribution to change, $ per package")
    ax.legend(frameon=False, fontsize=7)
    _style(ax)
    return _png(fig)


def did_png(daily: pd.DataFrame, result: dict) -> bytes | None:
    ev = next((e for e in result["events"] if e["design"]), None)
    if ev is None:
        return None
    d = daily[daily["included"]].copy()
    d["group"] = np.where(d["site_id"].isin(ev["sites"]), "treated", "comparison")
    d["week"] = d["business_date"] - pd.to_timedelta((d["business_date"].dt.dayofweek + 1) % 7, unit="D")
    cols = [f"{b}_cost" for b in result["metric"]["components"]]
    base0 = pd.Timestamp(result["periods"]["base"][0])
    # constant-mix index: weight each route type by its base-period share within the group
    d["cost"] = d[cols].sum(axis=1)
    w = d[(d["period"] == "base")].groupby(["group", "route_type"])["packages"].sum()
    w = w / w.groupby(level=0).transform("sum")
    r = d.groupby(["group", "week", "route_type"])[["cost", "packages"]].sum()
    r = (r["cost"] / r["packages"]).rename("rate").reset_index()
    r = r.merge(w.rename("w").reset_index(), on=["group", "route_type"])
    idx = (r.assign(x=r["rate"] * r["w"]).groupby(["group", "week"])["x"].sum()).unstack(0)
    idx = idx / idx[idx.index >= base0].iloc[:4].mean()
    fig, ax = plt.subplots(figsize=(8, 3.0))
    ax.plot(idx.index, idx["comparison"], color=GREY, lw=1.5, label="comparison sites")
    ax.plot(idx.index, idx["treated"], color=BLUE, lw=2, label=f"event sites {', '.join(ev['sites'])}")
    ax.axvline(pd.Timestamp(ev["start_date"]), color=INK, lw=0.8, ls="--")
    ax.set_ylabel("cost/pkg at constant mix\n(base period = 1)")
    ax.legend(frameon=False, fontsize=7)
    _style(ax)
    return _png(fig)


def reclass_png(daily: pd.DataFrame, result: dict) -> bytes | None:
    eps = result["reclass"]["episodes"]
    if not eps:
        return None
    e = eps[0]
    d = daily[daily["site_id"] == e["site_id"]].groupby("business_date")[
        ["packages", f"{e['from_bucket']}_cost", f"{e['to_bucket']}_cost"]].sum()
    c0 = pd.Timestamp(result["periods"]["base"][0])
    d = d[d.index >= c0]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    for b, col in ((e["from_bucket"], GREY), (e["to_bucket"], INK)):
        ax.plot(d.index, d[f"{b}_cost"] / d["packages"], color=col, lw=1.4, label=f"{b} $/pkg")
    for x in e["dates"]:
        ax.axvspan(pd.Timestamp(x) - pd.Timedelta(hours=12), pd.Timestamp(x) + pd.Timedelta(hours=12),
                   color=BLUE, alpha=0.12, lw=0)
    ax.legend(frameon=False, fontsize=7)
    ax.set_ylabel("$ per package")
    _style(ax)
    return _png(fig)


def anomaly_png(scores: pd.DataFrame, result: dict) -> bytes:
    al = pd.DataFrame(result["anomalies"]["alerts"])
    site = al["site_id"].value_counts().index[0] if len(al) else scores["site_id"].iloc[0]
    s = scores[scores["site_id"] == site]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.plot(s["business_date"], s["value"], color=GREY, lw=1.2, label="daily cost/pkg")
    ax.plot(s["business_date"], s["baseline"], color=INK, lw=0.8, ls=":", label="seasonal baseline (level + weekday profile)")
    a = s[s["alert"]]
    ax.scatter(a["business_date"], a["value"], color=BLUE, s=16, zorder=3, label="alert")
    ax.set_title(site, fontsize=8, loc="left")
    ax.legend(frameon=False, fontsize=7)
    _style(ax)
    return _png(fig)


def _f(v, nd=4, sign=False) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:+,.{nd}f}" if sign else f"{v:,.{nd}f}"


def _img(png: bytes | None, alt: str) -> str:
    if png is None:
        return ""
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{base64.b64encode(png).decode()}">'


def _table(head: list[str], rows: list[list], num_from: int = 1) -> str:
    th = "".join(f"<th{' class=num' if i >= num_from else ''}>{html.escape(h)}</th>" for i, h in enumerate(head))
    body = "".join("<tr>" + "".join(f"<td{' class=num' if i >= num_from else ''}>{c}</td>"
                                    for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><tr>{th}</tr>{body}</table>"


def _md_table(head: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def _largest(result: dict) -> str:
    f = result["shapley"]["factors"]
    k = max(f, key=lambda x: abs(f[x]))
    rest = sum(abs(v) for x, v in f.items() if x != k)
    tail = "more than all other factors combined" if abs(f[k]) > rest else "the largest single factor"
    return f"{LABELS.get(k, k)} moved cost per package {f[k]:+.3f} $/pkg: {tail}"


def headline_sentence(result: dict) -> str:
    h, sh = result["headline"], result["shapley"]["factors"]
    mix = sh["site_mix"] + sh["route_mix"]
    rate = sum(v for k, v in sh.items() if k.startswith("rate_"))
    verb = "rose" if h["change"] > 0 else "fell"
    return (f"Cost per package {verb} {h['change_pct']:+.1%} ({_f(h['change'], 3, True)} $/pkg, 95% CI "
            f"[{_f(h['change_ci'][0], 3, True)}, {_f(h['change_ci'][1], 3, True)}]): volume mix added "
            f"{_f(mix, 3, True)}, while like-for-like rates moved {_f(rate, 3, True)}.")


def write_report(result: dict, run_dir: Path, frames: dict) -> None:
    """Write report.html (self-contained) and report.md plus PNG charts into run_dir."""
    charts = {"waterfall": waterfall_png(result), "simpson": simpson_png(result),
              "drilldown": drilldown_png(frames["drilldown"]), "did": did_png(frames["daily"], result),
              "reclass": reclass_png(frames["daily"], result), "anomaly": anomaly_png(frames["scores"], result)}
    for k, v in charts.items():
        if v is not None:
            (run_dir / f"{k}.png").write_bytes(v)
    h, sh, b = result["headline"], result["shapley"], result["bootstrap"]
    sp, dq, m = result["simpson"], result["data_quality"], result["metric"]
    top_h = result["hypotheses"][0]
    plan = result["verification_plan"]
    first = plan[0] if plan else None
    did_ev = next((e for e in result["events"] if e["design"]), None)
    did = result["did"].get(did_ev["event_id"]) if did_ev else None

    fac_rows = []
    for k, v in sh["factors"].items():
        bb = b.get(f"shapley_{k}", {})
        fac_rows.append([LABELS.get(k, k), _f(v, 4, True),
                         f"[{_f(bb.get('ci_low'), 4, True)}, {_f(bb.get('ci_high'), 4, True)}]"])
    fac_rows.append(["<b>Total</b>", f"<b>{_f(sh['total_change'], 4, True)}</b>",
                     f"[{_f(h['change_ci'][0], 4, True)}, {_f(h['change_ci'][1], 4, True)}]"])
    br_rows = [[k.replace("_", " "), _f(v["mix"], 4, True), _f(v["rate"], 4, True),
                _f(v["interaction"], 4, True), _f(v["sum_check"], 1)] for k, v in result["bridges"].items()]
    sp_rows = [[g["group"], _f(g["rate_base"], 3), _f(g["rate_comparison"], 3), _f(g["change"], 4, True),
                f"{g['share_base']:.1%}", f"{g['share_comparison']:.1%}"] for g in sp["groups"]]
    dd = pd.DataFrame(result["drilldown_top"])
    dd_rows = [[f"{r.site_id} / {r.route_type}", _f(r.mix_contribution, 4, True),
                _f(r.rate_contribution, 4, True), _f(r.rate_labor, 4, True),
                _f(r.total_contribution, 4, True)] for r in dd.itertuples()]
    hy_rows = [[str(x["rank"]), html.escape(x["hypothesis"]), html.escape(x["prediction"]),
                _f(x["estimate"], 4, True), f"[{_f(x['ci'][0], 4, True)}, {_f(x['ci'][1], 4, True)}]",
                f"<b>{x['verdict']}</b>", html.escape(x["label"])] for x in result["hypotheses"]]
    plan_rows = [[str(p["order"]), html.escape(p["action"]), html.escape(p["why_first"]),
                  _f(p["expected_effect_usd_per_package"], 4, True)] for p in plan]
    cl_rows = [[html.escape(e["rule"]), str(e["rows_in"]), str(e["rows_affected"]), html.escape(e["action"])]
               for e in dq["cleaning_log"]]
    rec = result["reclass"]["episodes"]
    rec_rows = [[e["site_id"], f"{e['from_bucket']} -> {e['to_bucket']}", str(len(e["dates"])),
                 f"{e['amount_usd']:,.0f}", f"{e['net_usd']:,.0f}", f"{e['net_ratio']:.2f}"] for e in rec]
    cal = result["anomalies"]["calibration"]
    ver_rows = [[k, v["status"], v["definition_hash"], _f(v["total_change"], 4, True),
                 _f(v.get("rate_fleet"), 4, True), _f(v.get("rate_other"), 4, True)]
                for k, v in result["metric_versions"].items()]
    det_html = ""
    if cal:
        rec_by = cal["injected_spike_recall"]
        drow = []
        for name, fa_key, rk in (("Seasonally adjusted (primary)", "seasonally_adjusted", "recall_adjusted"),
                                 ("Simple seasonal baseline", "seasonal_naive", "recall_seasonal_naive"),
                                 ("Unadjusted (contrast)", "unadjusted", "recall_unadjusted")):
            drow.append([name, f"{cal[fa_key]['rate']:.2%}"] + [f"{r[rk]:.0%}" for r in rec_by])
        det_html = ("<p>Detector check on clean synthetic data (no drivers): false alerts per site-day and "
                    "recall of injected one-day cost spikes.</p>"
                    + _table(["Detector", "False alerts"] + [f"Recall +{r['lift']:.0%}" for r in rec_by], drow))
    snap = result["snapshot_sensitivity"]
    val = result.get("validation")

    def _pf(ok: bool) -> str:
        return "pass" if ok else f'<b style="color:{RED}">FAIL</b>'

    val_html = ""
    if val:
        vr = [[html.escape(c["quantity"]), _f(c["estimate"], 4, True), _f(c["truth"], 4, True),
               _f(c["error"], 4, True), _f(c["tolerance"], 4), _pf(c["passed"])] for c in val["checks"]]
        dr = [[html.escape(r["driver"]), _f(r["planted_contribution"], 4, True), _f(r["estimate"], 4, True),
               html.escape(r["estimated_by"])] for r in val["drivers"]]
        ev = val["events"]
        val_html = (
            "<h2>Synthetic truth: the planted drivers are recovered</h2>"
            + _table(["Quantity", "Estimate", "Truth (oracle)", "Error", "Tolerance", "Gate"], vr)
            + "<p><small>Truth = the same estimator applied to the noise-free expectation of the generator. "
              "Tolerance = max(recovery_tol, 2 bootstrap SE).</small></p>"
            + _table(["Planted driver (Shapley over drivers)", "Planted", "Estimated", "Estimated by"], dr)
            + f"<p>Reclass found at the planted site: {_pf(ev['reclass_site_found'])}; date recall "
              f"{ev['reclass_date_recall']:.0%}; amount error {_f(ev['reclass_amount_rel_error'] or 0, 3, True)}"
              f" (relative); zero-sum: {_pf(ev['reclass_zero_sum'])}. Simpson reversal detected: "
              f"{_pf(ev['simpson_reversal_detected'])}. Excluded site = planted outage: "
              f"{_pf(ev['excluded_sites_match_outage'])}. Planted labor spikes alerted: "
              f"{_f(ev['spike_recall'] or 0, 2)}.</p>")
    did_html = ""
    if did:
        est = did["estimate"]
        did_html = (f"<h2>Event {html.escape(did_ev['event_name'])}: the one driver with a design</h2>"
                    + _img(charts["did"], "DiD") +
                    f"<p>Route-stratified DiD vs {len(did_ev['controls'])} comparison sites: ATT "
                    f"<b>{_f(est['estimate'], 4, True)}</b> $/pkg on the network metric "
                    f"[{_f(est['ci_low'], 4, True)}, {_f(est['ci_high'], 4, True)}], i.e. "
                    f"{did['att_pct_on_treated']:+.1%} on the event sites' own cost. Placebo on "
                    f"{did['window'][0]}..{did['window'][1]} vs base: {_f(did['placebo']['att_metric'], 4, True)} "
                    f"[{_f(did['placebo']['ci'][0], 4, True)}, {_f(did['placebo']['ci'][1], 4, True)}]. "
                    f"Permutation over {did['permutation']['n_permutations']} site sets: p = "
                    f"{did['permutation']['p_value']:.3f}.</p><small>Assumes parallel trends between event "
                    "and comparison sites; the placebo checks only the pre-period.</small>")
    reg = result["regression_check"]
    rcc = next(c for c in result["sql_checks"]["reconciliation"]["checks"] if c["period"] == "comparison")
    page = f"""<!DOCTYPE html><html lang=en><head><meta charset=UTF-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>KPI diagnostics {result['run_id']}</title>
<style>body{{font:15px/1.5 Archivo,Arial,system-ui,sans-serif;color:{INK};max-width:920px;margin:40px auto;padding:0 20px}}
h1{{font-size:clamp(24px,4vw,36px);margin:0 0 4px}}h2{{font-size:19px;margin:34px 0 8px;border-top:1px solid {INK};padding-top:10px}}
.dec{{border-left:4px solid {BLUE};padding:8px 14px;margin:20px 0}}
table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border-bottom:1px solid {LIGHT};padding:5px 7px;text-align:left;vertical-align:top}}
.num{{text-align:right;font-family:'IBM Plex Mono',Consolas,monospace;font-variant-numeric:tabular-nums;white-space:nowrap}}
img{{max-width:100%}}small{{color:{GREY}}}</style></head><body>
<h1>Why did cost per package change?</h1>
<small>run {result['run_id']} - metric {m['name']} v{m['version']} ({m['definition_hash']}) - snapshot
{result['snapshot']['snapshot_id']} as of {result['snapshot']['snapshot_ts']} - base {result['periods']['base'][0]}..{result['periods']['base'][1]}
vs comparison {result['periods']['comparison'][0]}..{result['periods']['comparison'][1]} - v{result['package_version']}</small>
<div class=dec><b>{html.escape(headline_sentence(result))}</b><br>
Leading explanation: {html.escape(top_h['hypothesis'])} ({top_h['verdict']}, {html.escape(top_h['label'])}).
{('Verify first: ' + html.escape(first['action']) + '.') if first else ''}</div>
<p><b>Accounting decomposition is not causation.</b> The bridges below split the change into parts that add up
exactly; they do not say why each part moved. Only the event with a comparison group is labelled causal.</p>
<h2>{html.escape(_largest(result))}</h2>{_img(charts['waterfall'], 'waterfall')}
<small>Source: run {result['run_id']}; exact Shapley split over 7 factors (2^7 coalitions), efficiency gap
{sh['efficiency_gap']:.1e}.</small>
{_table(['Factor', '$/pkg', f"95% CI ({result['n_boot']} day-block draws)"], fac_rows)}
<h2>The split depends on the convention; the symmetric one is used</h2>
{_table(['Bridge variant', 'Mix', 'Rate', 'Interaction', 'Sum check'], br_rows)}
<p><small>Base- and comparison-weighted bridges disagree by the interaction term; the midpoint (Shapley)
bridge assigns it symmetrically and is the one used. Rate at constant base mix:
{_f(result['rate_at_constant_mix']['usd_per_package'], 4, True)} $/pkg ({result['rate_at_constant_mix']['pct']:+.2%}).</small></p>
<h2>{'Simpson reversal: every ' + sp['grain'].replace('_', ' ') + ' got cheaper, yet the total rose' if sp['reversal'] else 'No Simpson reversal at ' + sp['grain']}</h2>
{_img(charts['simpson'], 'simpson')}
{_table([sp['grain'], 'Base', 'Comparison', 'Change', 'Share base', 'Share comp.'], sp_rows)}
<p>{html.escape(sp['explanation'])}.</p>
<h2>Drill-down: where the change sits</h2>{_img(charts['drilldown'], 'drilldown')}
<small>Mix is measured against the average rate, so moving volume into a costlier-than-average segment is positive.</small>
{_table(['Segment', 'Mix', 'Rate', 'of which labor', 'Total'], dd_rows)}
<h2>Competing explanations, tested</h2>
{_table(['#', 'Hypothesis', 'Prediction if true', 'Estimate', '95% CI', 'Verdict', 'Label'], hy_rows, 3)}
<p><small>Sanity regression (log cost/pkg, weekday dummies, site-clustered SE): pooled period effect
{reg['pooled_no_fe']['pct']:+.2%}; with site x route fixed effects {reg['segment_fe']['pct']:+.2%}
[{reg['segment_fe']['ci_pct'][0]:+.2%}, {reg['segment_fe']['ci_pct'][1]:+.2%}] - the sign flip is the mix
effect. Agrees with the decomposition: {reg['agrees_with_decomposition']}.</small></p>
{did_html}
<h2>Recommended verification plan</h2>{_table(['#', 'Action', 'Why', 'Effect $/pkg'], plan_rows, 3)}
<h2>{'A reclass, not a saving' if rec else 'No reclass detected'}</h2>{_img(charts['reclass'], 'reclass')}
{_table(['Site', 'Buckets', 'Days', 'Moved $', 'Net $', 'Net ratio'], rec_rows) if rec else ''}
<p><small>Metric versions: v1 excludes the 'other' bucket, so the reclass shows up as a fleet saving.</small></p>
{_table(['Version', 'Status', 'Hash', 'Total change', 'Fleet', 'Other'], ver_rows)}
<h2>Daily anomalies</h2>{_img(charts['anomaly'], 'anomaly')}
<p>{result['anomalies']['n_alerts_comparison']} site-day alerts in the comparison period (|robust z| >=
{result['config']['anomaly']['z_threshold']} on the seasonally adjusted log rate: trailing level + weekday profile pooled across sites).
{('False-alert rate on clean synthetic data: ' + f"{cal['seasonally_adjusted']['rate']:.2%} (SE {cal['seasonally_adjusted']['se']:.2%}, "
  + f"{cal['seasonally_adjusted']['scored_site_days']} site-days) vs budget {cal['budget']:.0%}: " + _pf(cal['within_budget']) + '.') if cal else ''}</p>
{det_html}
<h2>Data quality and reconciliation</h2>
{_table(['Cleaning rule', 'Rows in', 'Affected', 'Action'], cl_rows, 1)}
<p>Excluded sites (coverage): {', '.join(dq['flags']['excluded_sites']) or 'none'}. Zero-package segment-days:
{dq['flags']['zero_denominator_segment_days']}. Grain unique: {_pf(result['sql_checks']['grain']['passed'])}.
Reconciliation (segments sum to total, ratio of sums): {_pf(result['sql_checks']['reconciliation']['passed'])};
in the comparison period a mean of segment ratios would read {rcc['mean_of_segment_ratios']:.3f}
instead of the correct ratio of sums {rcc['ratio_of_sums']:.3f}. Naive pipeline
(no dedupe, UTC dates, all versions, all sites): change {_f(result['naive_change'], 4, True)} vs cleaned
{_f(h['change'], 4, True)}.</p>
{('<p>At the early snapshot ' + str(snap['snapshot']['snapshot_ts']) + ', ' + str(snap['late_rows_excluded'])
  + ' rows had not arrived; the change would have read ' + _f(snap['total_change'], 4, True) + ' (mix '
  + _f(snap['mix'], 4, True) + ', rate ' + _f(snap['rate'], 4, True) + '). Each snapshot id reproduces exactly.</p>') if snap else ''}
{val_html}
<p><small>Synthetic data with planted drivers; no real operations are represented. Contributions are
$ per package of the metric; dollar amounts are simulated and illustrative, not realised savings.</small></p>
</body></html>"""
    (run_dir / "report.html").write_text(page, encoding="utf-8")

    md = [f"# KPI diagnostics - run `{result['run_id']}`", "",
          f"Metric `{m['name']}` v{m['version']} (hash {m['definition_hash']}), snapshot "
          f"`{result['snapshot']['snapshot_id']}`.", "", f"**{headline_sentence(result)}**", "",
          "Accounting decomposition is not causation; only design-backed events are labelled causal.", "",
          "## Shapley factors ($/pkg)", ""]
    md += _md_table(["Factor", "$/pkg", "95% CI"], [[r[0].replace("<b>", "").replace("</b>", ""),
                                                     r[1].replace("<b>", "").replace("</b>", ""), r[2]]
                                                    for r in fac_rows])
    md += ["", "![waterfall](waterfall.png)", "", "## Bridge variants", ""]
    md += _md_table(["Variant", "Mix", "Rate", "Interaction"], [r[:4] for r in br_rows])
    md += ["", f"## Simpson check ({sp['grain']})", "", sp["explanation"], "", "![simpson](simpson.png)", "",
           "## Hypotheses", ""]
    md += _md_table(["#", "Hypothesis", "Estimate", "CI", "Verdict", "Label"],
                    [[x["rank"], x["hypothesis"], _f(x["estimate"], 4, True),
                      f"[{_f(x['ci'][0], 4, True)}, {_f(x['ci'][1], 4, True)}]", x["verdict"], x["label"]]
                     for x in result["hypotheses"]])
    md += ["", "## Verification plan", ""] + [f"{p['order']}. {p['action']} ({p['why_first']})" for p in plan]
    md += ["", "## Cleaning log", ""]
    md += _md_table(["Rule", "Rows in", "Affected", "Action"],
                    [[e["rule"], e["rows_in"], e["rows_affected"], e["action"]] for e in dq["cleaning_log"]])
    if val:
        md += ["", "## Synthetic truth recovery", ""]
        md += _md_table(["Quantity", "Estimate", "Truth", "Error", "Tolerance", "Passed"],
                        [[c["quantity"], _f(c["estimate"], 4, True), _f(c["truth"], 4, True),
                          _f(c["error"], 4, True), _f(c["tolerance"], 4), c["passed"]] for c in val["checks"]])
    md += ["", "Synthetic data; dollar figures are illustrative."]
    (run_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
