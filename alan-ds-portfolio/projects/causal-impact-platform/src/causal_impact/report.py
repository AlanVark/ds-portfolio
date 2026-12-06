"""Self-contained HTML + Markdown decision report. Charts are embedded as base64 PNG.

Design: Archivo/Arial, black text, one blue highlight, red only for failures, thin rules, chart titles
that state the finding, a source line under every chart, greys + one highlight.
"""
from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, GREY, LIGHT, BLUE, RED = "#111111", "#6B7280", "#D9D9D6", "#0066FF", "#E2231A"


def _png(fig) -> bytes:
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _clean_axes(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, labelsize=8)


def event_study_png(result: dict) -> bytes:
    """Event-study coefficients with bootstrap band and (if simulated) the true path."""
    es = result["event_study"]
    x = [r["e"] for r in es]
    y = [r["estimate"] for r in es]
    lo = [r["ci_low"] for r in es]
    hi = [r["ci_high"] for r in es]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvline(-0.5, color=LIGHT, lw=0.8, ls="--")
    ax.fill_between(x, lo, hi, color=BLUE, alpha=0.12, lw=0)
    ax.plot(x, y, color=BLUE, lw=1.8, marker="o", ms=3, label="Cohort-time DiD")
    truth = [(r["e"], r["true_value"]) for r in es if "true_value" in r]
    if truth:
        ax.plot(*zip(*truth, strict=True), color=INK, lw=1, ls=":", label="Simulated truth")
    _clean_axes(ax)
    ax.set_xlabel("Weeks since adoption")
    ax.set_ylabel(result["config"]["data"]["outcome"])
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    return _png(fig)


def comparison_png(result: dict) -> bytes:
    """Forest plot: every estimator against the truth of its own estimand."""
    rows = result["comparison_table"]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 0.9), dpi=150)
    for i, r in enumerate(rows):
        yy = len(rows) - 1 - i
        col = BLUE if r["role"] == "primary" else (GREY if r["role"] in ("baseline", "common default")
                                                   else INK)
        if r["ci_low"] is not None:
            ax.plot([r["ci_low"], r["ci_high"]], [yy, yy], color=col, lw=1.6)
        ax.plot(r["estimate"], yy, "o", color=col, ms=5)
        if r["true_value"] is not None:
            ax.plot(r["true_value"], yy, "|", color=INK, ms=12, mew=1.4)
    ax.axvline(0, color=LIGHT, lw=0.8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["estimator"] for r in rows][::-1], fontsize=8)
    ax.set_xlabel("Effect on cost per unit ($/unit); | = simulated truth for that estimand", fontsize=8)
    _clean_axes(ax)
    return _png(fig)


def overlap_png(ov: dict) -> bytes:
    """Mirrored propensity histograms (adopters up, non-adopters down) with trimming bounds."""
    edges = ov["bin_edges"]
    width = edges[1] - edges[0]
    mids = [(a + b) / 2 for a, b in zip(edges[:-1], edges[1:], strict=True)]
    fig, ax = plt.subplots(figsize=(8, 3.0), dpi=150)
    ax.bar(mids, ov["hist_treated"], width=width * 0.95, color=BLUE, label="Adopters")
    ax.bar(mids, [-v for v in ov["hist_control"]], width=width * 0.95, color=GREY, label="Non-adopters")
    for b in ov["trim"]:
        ax.axvline(b, color=INK, lw=0.8, ls="--")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Estimated propensity to adopt (pre-period covariates); dashed = trimming bounds")
    ax.set_ylabel("Stations")
    ax.legend(frameon=False, fontsize=8)
    _clean_axes(ax)
    return _png(fig)


def _hs_scale(outcome: str) -> tuple[float, str]:
    return (1.0, "$ per customer") if outcome == "spend" else (100.0, "percentage points")


def hillstrom_png(hs: dict) -> bytes:
    """One panel per outcome: observational estimators vs the experimental benchmark band."""
    outs = list(hs["outcomes"])
    fig, axes = plt.subplots(1, len(outs), figsize=(9, 2.9), dpi=150, squeeze=False)
    labels = {"naive": "Naive", "regression": "Regression", "ipw": "IPW", "aipw": "AIPW"}
    for ax, o in zip(axes[0], outs, strict=True):
        k, unit = _hs_scale(o)
        r = hs["outcomes"][o]
        b = r["benchmark_att"]
        ax.axvspan(b["ci_low"] * k, b["ci_high"] * k, color=BLUE, alpha=0.12, lw=0)
        ax.axvline(b["estimate"] * k, color=BLUE, lw=1.4)
        names = list(r["estimators"])
        for i, m in enumerate(names):
            e = r["estimators"][m]
            yy = len(names) - 1 - i
            col = GREY if m == "naive" else (BLUE if m == "aipw" else INK)
            ax.plot([e["ci_low"] * k, e["ci_high"] * k], [yy, yy], color=col, lw=1.6)
            ax.plot(e["estimate"] * k, yy, "o", color=col, ms=5)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([labels.get(m, m) for m in names][::-1], fontsize=8)
        ax.set_title(f"{o} ({unit})", fontsize=9, color=INK, loc="left")
        _clean_axes(ax)
    return _png(fig)


def _fmt(v, nd=4):
    return "n/a" if v is None else f"{v:,.{nd}f}"


def _ci(lo, hi, nd=4) -> str:
    return "-" if lo is None else f"[{_fmt(lo, nd)}, {_fmt(hi, nd)}]"


def _gate(v) -> str:
    return "pass" if v else ("n/a" if v is None else "FAIL")


def _b64(png: bytes) -> str:
    return base64.b64encode(png).decode()


def _table(headers: list[str], rows: list[list], num_from: int = 1, num_to: int | None = None) -> str:
    hi = len(headers) if num_to is None else num_to

    def cls(i: int) -> str:
        return " class=num" if num_from <= i < hi else ""

    th = "".join(f"<th{cls(i)}>{html.escape(h)}</th>" for i, h in enumerate(headers))
    body = "".join("<tr>" + "".join(f"<td{cls(i)}>{html.escape(str(c))}</td>" for i, c in enumerate(r))
                   + "</tr>" for r in rows)
    return f"<table><tr>{th}</tr>{body}</table>"


def _md_table(headers: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def _sections(result: dict) -> dict:
    """Build every table once so HTML and Markdown show the same numbers."""
    dg = result["diagnostics"]
    s = {}
    cl = result["cleaning"]
    s["cleaning"] = (["Rule", "Rows before", "Rows dropped", "Definition"],
                     [[r["rule"], r["rows_before"], r["rows_dropped"], r["description"]] for r in cl["log"]])
    s["comparison"] = (["Estimator", "Estimand", "Estimate", "95% CI", "Truth", "Error"],
                       [[r["estimator"], r["estimand"], _fmt(r["estimate"]), _ci(r["ci_low"], r["ci_high"]),
                         _fmt(r["true_value"]), _fmt(r["error"])] for r in result["comparison_table"]])
    gd = result["group_decisions"]
    grp = []
    for name, est in result["cohorts"].items():
        grp.append([f"cohort g={name}", _fmt(est["estimate"]), _ci(est["ci_low"], est["ci_high"]),
                    _fmt(est.get("true_value")), gd["cohort"][name]["decision"]])
    for name, est in result["segments"].items():
        if "error" in est:
            grp.append([f"segment {name}", "n/a", "-", "n/a", gd["segment"][name]["decision"]])
        else:
            grp.append([f"segment {name}", _fmt(est["estimate"]), _ci(est["ci_low"], est["ci_high"]),
                        _fmt(est.get("true_value")), gd["segment"][name]["decision"]])
    s["groups"] = (["Group", "ATT", "95% CI", "Truth", "Recommendation"], grp)
    s["gates"] = (["Gate", "Result"], [[k, _gate(v)] for k, v in dg["gates"].items()])
    ts = dg["trend_sensitivity"]
    s["diag"] = (["Check", "Value"], [
        ["Pre-trend joint test p", _fmt(dg["pretrend"]["p_value"], 3)],
        ["Placebo ATT [95% CI]", f"{_fmt(dg['placebo']['estimate'])} "
                                 f"{_ci(dg['placebo']['ci_low'], dg['placebo']['ci_high'])}"],
        ["Max |SMD| pre-period covariates (cohort vs never)", _fmt(dg["max_abs_smd"], 3)],
        ["Linear pre-trend slope ($/unit/week)", _fmt(ts.get("pre_trend_slope"), 5)],
        ["Trend-adjusted avg post effect", _fmt(ts.get("trend_adjusted_avg_post_effect"))],
        ["Breakdown trend slope ($/unit/week)", _fmt(ts.get("breakdown_slope"), 5)],
    ])
    cs = result.get("cross_section")
    if cs:
        s["balance"] = (["Covariate", "Mean adopters", "Mean non-adopters", "Weighted non-adopters",
                         "SMD before", "SMD after"],
                        [[b["covariate"], _fmt(b["mean_treated"], 3), _fmt(b["mean_control"], 3),
                          _fmt(b["mean_control_weighted"], 3), _fmt(b["smd_before"], 3),
                          _fmt(b["smd_after"], 3)] for b in cs["balance"]])
        ov = cs["overlap"]
        s["overlap"] = (["Measure", "Value"], [
            ["Stations (adopters / non-adopters)", f"{ov['n_treated']} / {ov['n_control']}"],
            ["Trimming bounds", f"[{ov['trim'][0]}, {ov['trim'][1]}]"],
            ["Trimmed adopters / non-adopters", f"{ov['n_trimmed_treated']} / {ov['n_trimmed_control']}"],
            ["Effective sample size, weighted non-adopters", _fmt(ov["ess_control_weighted"], 1)],
            ["Propensity range", f"{_fmt(ov['e_min'], 3)} to {_fmt(ov['e_max'], 3)}"],
        ])
    xs = dg.get("cross_section_sensitivity")
    if xs:
        ev = xs["evalue"]
        oc = xs["omitted_confounder"]
        s["evalue"] = (["Measure", "Value"], [
            ["Standardised difference d (AIPW / SD control)", _fmt(ev["standardised_difference"], 3)],
            ["Approximate risk ratio exp(0.91|d|)", _fmt(ev["rr_approx"], 3)],
            ["E-value, point estimate", _fmt(ev["evalue_point"], 2)],
            ["E-value, CI limit nearest zero", _fmt(ev["evalue_ci"], 2)],
            ["gamma x delta needed to explain away", _fmt(oc["breakdown_gamma_times_delta"])],
            ["... relative to shift from all observed covariates", _fmt(oc.get("breakdown_vs_observed"), 2)],
        ])
        s["confounder"] = (["gamma ($/unit)", "delta", "bias", "adjusted AIPW", "explained away"],
                           [[_fmt(r["gamma"], 3), _fmt(r["delta"], 2), _fmt(r["bias"]), _fmt(r["adjusted"]),
                             "yes" if r["explained_away"] else "no"] for r in oc["rows"]])
    hs = result.get("hillstrom")
    if hs:
        rows = []
        for o, r in hs["outcomes"].items():
            k, unit = _hs_scale(o)
            nd = 3 if o == "spend" else 2
            rows.append([o, "RCT ATE (full randomized sample)", _fmt(r["rct_ate"]["estimate"] * k, nd),
                         _ci(r["rct_ate"]["ci_low"] * k, r["rct_ate"]["ci_high"] * k, nd), "-", "-"])
            b = r["benchmark_att"]
            rows.append([o, "Experimental benchmark ATT (target)", _fmt(b["estimate"] * k, nd),
                         _ci(b["ci_low"] * k, b["ci_high"] * k, nd), "0", "-"])
            for m, e in r["estimators"].items():
                rows.append([o, f"{m} (confounded sample)", _fmt(e["estimate"] * k, nd),
                             _ci(e["ci_low"] * k, e["ci_high"] * k, nd), _fmt(e["bias"] * k, nd),
                             _ci(e["bias_ci_low"] * k, e["bias_ci_high"] * k, nd)])
        s["hillstrom"] = (["Outcome", "Estimator", "Estimate", "95% CI", "Bias vs benchmark",
                           "Bias 95% CI"], rows)
        s["hs_clean"] = (["Rule", "Rows before", "Rows dropped", "Rows fixed", "Definition"],
                         [[r["rule"], r["rows_before"], r["rows_dropped"], r.get("rows_fixed", 0),
                           r["description"]]
                          for r in hs["cleaning_log"]])
    return s


def _headline_titles(result: dict) -> dict:
    t = {}
    tab = {r["estimator"]: r for r in result["comparison_table"]}
    prim = tab["Cohort-time DiD (bootstrap)"]
    naive = tab["Naive pre/post (adopters only)"]
    if prim["error"] is not None:
        t["comparison"] = (f"Naive pre/post misses the simulated truth by {_fmt(naive['error'], 3)} $/unit; "
                           f"cohort-time DiD by {_fmt(prim['error'], 3)}")
    else:
        t["comparison"] = f"Cohort-time DiD estimates {_fmt(prim['estimate'], 3)} $/unit"
    es = [r for r in result["event_study"] if r["e"] >= 0]
    if es:
        t["event"] = (f"The effect deepens with exposure: {_fmt(es[0]['estimate'], 3)} $/unit at adoption, "
                      f"{_fmt(es[-1]['estimate'], 3)} after {es[-1]['e']} weeks")
    cs = result.get("cross_section")
    if cs:
        ov = cs["overlap"]
        n_trim = ov["n_trimmed_treated"] + ov["n_trimmed_control"]
        n_all = ov["n_treated"] + ov["n_control"]
        t["overlap"] = (f"Size drives adoption: {n_trim} of {n_all} stations fall "
                        f"outside the trimming bounds; weighted controls are worth "
                        f"{ov['ess_control_weighted']:.0f} stations")
    hs = result.get("hillstrom")
    if hs and "visit" in hs["outcomes"]:
        v = hs["outcomes"]["visit"]["estimators"]
        t["hillstrom"] = (f"Confounding biases the naive visit effect by {v['naive']['bias'] * 100:+.2f} pp; "
                          f"AIPW cuts it to {v['aipw']['bias'] * 100:+.2f} pp")
    elif hs:
        t["hillstrom"] = "Observational estimators against the experimental benchmark"
    return t


def write_report(result: dict, run_dir: Path) -> None:
    """Write report.md, report.html and the PNG charts into run_dir."""
    charts = {"event": event_study_png(result), "comparison": comparison_png(result)}
    if result.get("cross_section"):
        charts["overlap"] = overlap_png(result["cross_section"]["overlap"])
    if result.get("hillstrom"):
        charts["hillstrom"] = hillstrom_png(result["hillstrom"])
    files = {"event": "event_study.png", "comparison": "estimator_comparison.png",
             "overlap": "propensity_overlap.png", "hillstrom": "hillstrom_validation.png"}
    for k, png in charts.items():
        (run_dir / files[k]).write_bytes(png)

    o, dec, dg = result["overall"], result["decision"], result["diagnostics"]
    s = _sections(result)
    titles = _headline_titles(result)
    cl = result["cleaning"]
    truth = o.get("true_value")
    hs = result.get("hillstrom")
    nboot = result["config"]["estimation"]["n_boot"]
    rid = result["run_id"]

    md = [f"# Causal impact report - run `{rid}`", "",
          f"**Recommendation: {dec['decision']}** - {dec['reason']}", "",
          f"Primary estimate (cohort-time DiD): {_fmt(o['estimate'])} $/unit "
          f"{_ci(o['ci_low'], o['ci_high'])}"
          + (f"; simulated truth {_fmt(truth)}." if truth is not None else "."),
          "", "## 1. Data cleaning", "",
          f"{cl['rows_in']} raw rows -> {cl['rows_out']} analysed ({cl['rows_dropped']} dropped).", ""]
    md += _md_table(*s["cleaning"])
    md += ["", "## 2. Estimator comparison", "", titles["comparison"], ""] + _md_table(*s["comparison"])
    md += ["", "![Estimator comparison](estimator_comparison.png)", "",
           "## 3. Event study", "", titles.get("event", ""), "", "![Event study](event_study.png)", "",
           "## 4. Rollout by cohort and segment", ""] + _md_table(*s["groups"])
    md += ["", "## 5. Identification gates", ""] + _md_table(*s["gates"]) + [""] + _md_table(*s["diag"])
    if "overlap" in s:
        md += ["", "## 6. Overlap and balance (station-level estimators)", "", titles["overlap"], "",
               "![Propensity overlap](propensity_overlap.png)", ""] + _md_table(*s["overlap"])
        md += [""] + _md_table(*s["balance"])
    if "evalue" in s:
        md += ["", "## 7. Sensitivity to unmeasured confounding", ""] + _md_table(*s["evalue"])
        md += [""] + _md_table(*s["confounder"])
    if hs:
        sel = hs["selection"]
        md += ["", "## 8. Real-data validation: Hillstrom e-mail experiment", "", titles["hillstrom"], "",
               f"Randomized customers: {sel['n_full']}; confounded observational sample: {sel['n_kept']} "
               f"({sel['n_kept_treated']} e-mailed, {sel['n_kept_control']} controls); "
               f"{hs['n_boot']} bootstrap draws.", "",
               "![Hillstrom validation](hillstrom_validation.png)", ""]
        md += _md_table(*s["hillstrom"]) + [""] + _md_table(*s["hs_clean"])
    md += ["", "## Warnings", ""] + [f"- {w}" for w in dg["warnings"] or ["none"]]
    md += ["", "Limitations: parallel trends and selection on observables are assumptions, not results; "
           "the simulator has a known data-generating process that real operations do not. Station data is "
           "synthetic; the Hillstrom check uses public data."]
    (run_dir / "report.md").write_text("\n".join(md), encoding="utf-8")

    def img(key: str, alt: str, source: str) -> str:
        if key not in charts:
            return ""
        return (f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{_b64(charts[key])}">'
                f"<p class=src>Source: {html.escape(source)}</p>")

    dec_cls = "dec fail" if dec["decision"] == "HOLD_DESIGN_FAILED" else "dec"
    parts = [
        f"<h1>Causal impact report</h1><p class=meta>run {rid} &middot; {result['created_at']} &middot; "
        f"v{result['package_version']} &middot; synthetic station panel"
        f"{' + public Hillstrom data' if hs else ''}</p>",
        f"<div class='{dec_cls}'><b>{dec['decision']}</b> &mdash; {html.escape(dec['reason'])}<br>"
        f"Primary estimate (cohort-time DiD): <b>{_fmt(o['estimate'])} $/unit</b> "
        f"{_ci(o['ci_low'], o['ci_high'])}"
        f"{'; simulated truth ' + _fmt(truth) if truth is not None else ''}.</div>",
        f"<h2>1. Cleaning removed {cl['rows_dropped']} of {cl['rows_in']} raw rows before any estimate</h2>",
        _table(*s["cleaning"], num_from=1, num_to=3),
        f"<h2>2. {html.escape(titles['comparison'])}</h2>", _table(*s["comparison"], num_from=2),
        img("comparison", "Estimator comparison",
            f"run {rid}; DiD rows: station-clustered bootstrap ({nboot} draws); station-level rows: "
            "Welch, CR1, or stratified station bootstrap."),
        f"<h2>3. {html.escape(titles.get('event', 'Event study'))}</h2>",
        img("event", "Event study", f"run {rid}, station-clustered bootstrap ({nboot} draws)."),
        "<h2>4. Rollout recommendation by cohort and segment</h2>",
        _table(*s["groups"], num_from=1, num_to=4),
        "<p class=src>Same gates and practical threshold as the overall decision. Segment intervals use "
        "up to 299 bootstrap draws.</p>",
        "<h2>5. Identification gates</h2>", _gate_table(s["gates"]), _table(*s["diag"], num_from=1),
    ]
    if "overlap" in s:
        parts += [f"<h2>6. {html.escape(titles['overlap'])}</h2>",
                  img("overlap", "Propensity overlap",
                      f"run {rid}; logistic propensity (IRLS) on pre-period covariates."),
                  _table(*s["overlap"], num_from=1),
                  "<h3>Covariate balance before and after ATT weighting</h3>",
                  _table(*s["balance"], num_from=1)]
    if "evalue" in s:
        parts += ["<h2>7. Sensitivity: how strong would a hidden confounder have to be?</h2>",
                  _table(*s["evalue"], num_from=1),
                  "<p class=src>E-value: VanderWeele &amp; Ding (2017), continuous outcome via RR &asymp; "
                  "exp(0.91 d). Grid: bias = gamma &times; delta for a binary hidden confounder.</p>",
                  _table(*s["confounder"], num_from=0, num_to=4)]
    if hs:
        sel = hs["selection"]
        parts += [f"<h2>8. {html.escape(titles['hillstrom'])}</h2>",
                  f"<p>Hillstrom (2008) randomized {sel['n_full']:,} customers to e-mail or no e-mail. We "
                  f"deliberately confound it by keeping engaged e-mailed customers and lapsed controls "
                  f"(seed {sel['seed']}): {sel['n_kept']:,} remain ({sel['n_kept_treated']:,} e-mailed, "
                  f"{sel['n_kept_control']:,} controls). The target is the experimental ATT for the retained "
                  "e-mailed population (blue line and band).</p>",
                  img("hillstrom", "Hillstrom validation",
                      f"Hillstrom MineThatData e-mail experiment; {hs['n_boot']} joint customer "
                      "bootstrap draws."),
                  _table(*s["hillstrom"], num_from=2),
                  "<h3>Hillstrom cleaning log</h3>", _table(*s["hs_clean"], num_from=1, num_to=4)]
    warns = "".join(f"<li>{html.escape(w)}</li>" for w in dg["warnings"]) or "<li>none</li>"
    parts += [f"<h2>Warnings</h2><ul>{warns}</ul>",
              "<p class=src>Parallel trends and selection on observables are assumptions, not results. The "
              "station panel is synthetic with a known truth; no figure here is a realised saving. "
              "Recommendations are read-only; a rollout needs human approval.</p>"]
    page = f"""<!DOCTYPE html><html lang=en><head><meta charset=UTF-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Causal impact report {rid}</title>
<style>body{{font:15px/1.5 Archivo,Arial,system-ui,sans-serif;color:{INK};max-width:960px;
margin:40px auto;padding:0 20px;background:#fff}}
h1{{font-size:clamp(26px,4vw,40px);margin:0 0 4px;letter-spacing:-.01em}}
h2{{font-size:19px;margin:36px 0 10px;border-top:1px solid {INK};padding-top:12px}}
h3{{font-size:15px;margin:20px 0 8px}}.meta,.src{{color:{GREY};font-size:12px}}
.dec{{border-left:4px solid {BLUE};padding:8px 14px;margin:20px 0}}.dec.fail{{border-left-color:{RED}}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0}}
td,th{{border-bottom:1px solid {LIGHT};padding:5px 8px;text-align:left;vertical-align:top}}
th{{border-bottom:1px solid {INK};font-weight:600}}
.num{{text-align:right;font-family:'IBM Plex Mono',Consolas,monospace;font-variant-numeric:tabular-nums}}
.bad{{color:{RED};font-weight:600}}img{{max-width:100%;display:block;margin:8px 0 0}}</style></head><body>
{''.join(parts)}
</body></html>"""
    (run_dir / "report.html").write_text(page, encoding="utf-8")


def _gate_table(spec: tuple) -> str:
    headers, rows = spec
    body = "".join(f"<tr><td>{html.escape(r[0])}</td><td class='num{' bad' if r[1] == 'FAIL' else ''}'>"
                   f"{r[1]}</td></tr>" for r in rows)
    return f"<table><tr><th>{headers[0]}</th><th class=num>{headers[1]}</th></tr>{body}</table>"
