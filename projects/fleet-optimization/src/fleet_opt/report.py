"""Self-contained HTML + Markdown report: frontier, plan comparison, sensitivity, route map, benchmark."""
from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, GREY, LIGHT, BLUE, RED = "#111111", "#6B7280", "#D9D9D6", "#0066FF", "#E2231A"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": GREY,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def _clean_axes(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    return buf.getvalue()


def frontier_png(rows: list[dict], chosen_penalty: float) -> bytes:
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    pts = sorted(rows, key=lambda r: r["service_level"])
    ax.plot([100 * r["service_level"] for r in pts if r["pareto"]],
            [r["operating_cost"] for r in pts if r["pareto"]], color=GREY, lw=1, zorder=1)
    for r in pts:
        c = BLUE if abs(r["penalty_per_unit"] - chosen_penalty) < 1e-9 else GREY
        ax.scatter(100 * r["service_level"], r["operating_cost"], color=c, s=28, zorder=2)
        ax.annotate(f"${r['penalty_per_unit']:g}/unit", (100 * r["service_level"], r["operating_cost"]),
                    textcoords="offset points", xytext=(5, -10), fontsize=7, color=GREY)
    ax.set_xlabel("Expected service level, held-out scenarios (%)")
    ax.set_ylabel("Operating cost ($/day)")
    _clean_axes(ax)
    return _png(fig)


def comparison_png(rows: list[dict]) -> bytes:
    rows = sorted(rows, key=lambda r: r["expected_total_cost"], reverse=True)
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    y = range(len(rows))
    colors = [BLUE if r["method"] == "stochastic_saa" else LIGHT for r in rows]
    ax.barh(list(y), [r["expected_total_cost"] for r in rows], xerr=[1.96 * r["total_cost_se"] for r in rows],
            color=colors, ecolor=GREY)
    ax.set_yticks(list(y), [r["method"] for r in rows])
    lo = min(r["expected_total_cost"] for r in rows)
    ax.set_xlim(lo * 0.9, max(r["expected_total_cost"] for r in rows) * 1.03)
    ax.set_xlabel("Expected total cost incl. unmet-unit penalty ($/day), 95% CI")
    _clean_axes(ax)
    return _png(fig)


def sensitivity_png(rows: list[dict]) -> bytes:
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    m = [r["ev_fixed_cost_multiplier"] for r in rows]
    ax.bar(m, [r["ev_vehicles"] for r in rows], width=0.08, color=LIGHT, label="EV units in plan")
    ax.set_xlabel("EV fixed cost multiplier (1.0 = input)")
    ax.set_ylabel("EV units (vans + bikes)")
    ax2 = ax.twinx()
    ax2.plot(m, [r["expected_total_cost"] for r in rows], color=BLUE, marker="o", ms=3)
    ax2.set_ylabel("Expected cost ($/day)", color=BLUE)
    for a in (ax, ax2):
        a.spines["top"].set_visible(False)
    return _png(fig)


def route_map_png(xy: list[list[float]], routes: list[list[int]]) -> bytes:
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    longest = max(range(len(routes)), key=lambda i: len(routes[i])) if routes else -1
    for i, r in enumerate(routes):
        pts = [xy[0]] + [xy[c] for c in r] + [xy[0]]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=BLUE if i == longest else GREY,
                lw=1.4 if i == longest else 0.8, zorder=2 if i == longest else 1)
    ax.scatter([p[0] for p in xy[1:]], [p[1] for p in xy[1:]], s=8, color=INK, zorder=3)
    ax.scatter([xy[0][0]], [xy[0][1]], s=60, marker="s", color=BLUE, zorder=4)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return _png(fig)


def _f(v, nd=2, pct=False) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "NO"
    if pct:
        return f"{100 * v:.{nd}f}%"
    if isinstance(v, float):
        return f"{v:,.{nd}f}"
    return html.escape(str(v))


def _table(rows: list[dict], cols: list[tuple[str, str, dict]]) -> str:
    head = "".join(f"<th>{html.escape(t)}</th>" for _, t, _ in cols)
    body = ""
    for r in rows:
        tds = ""
        for key, _, fmt in cols:
            v = r.get(key)
            cls = " class=num" if isinstance(v, (int, float)) and not isinstance(v, bool) else ""
            if v is False:
                cls = " class=fail"
            tds += f"<td{cls}>{_f(v, **fmt)}</td>"
        body += f"<tr>{tds}</tr>"
    return f"<table><tr>{head}</tr>{body}</table>"


def _md_table(rows: list[dict], cols: list[tuple[str, str, dict]]) -> list[str]:
    out = ["| " + " | ".join(t for _, t, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(html.unescape(_f(r.get(k), **fmt)) for k, _, fmt in cols) + " |")
    return out


def write_report(result: dict, routes: dict, run_dir: Path) -> None:
    """Write report.html (self-contained), report.md and the chart PNGs into run_dir."""
    rec = result["recommendation"]
    comp = result["comparison"]
    by = {r["method"]: r for r in comp}
    stoch = by["stochastic_saa"]
    pen = result["config"]["model"]["penalty_per_unit"]
    imgs = {}
    imgs["comparison"] = comparison_png(comp)
    if result["frontier"]:
        imgs["frontier"] = frontier_png(result["frontier"], pen)
    if result["sensitivity_ev_cost"]:
        imgs["sensitivity"] = sensitivity_png(result["sensitivity_ev_cost"])
    map_name = next((n for n in ("solomon100_R101", "solomon100_C101") if n in routes), next(iter(routes), None))
    if map_name:
        imgs["route_map"] = route_map_png(routes[map_name]["xy"], routes[map_name]["routes"])
    for k, b in imgs.items():
        (run_dir / f"{k}.png").write_bytes(b)

    def img(k: str, alt: str) -> str:
        if k not in imgs:
            return "<p><small>chart not produced in this run</small></p>"
        return f'<img alt="{alt}" src="data:image/png;base64,{base64.b64encode(imgs[k]).decode()}">'

    d50 = by.get("deterministic_p50")
    g90 = by.get("greedy_p90")
    t_comp = (f"Planning to the P50 forecast costs ${d50['diff_vs_ref']:,.0f}/day more than the stochastic plan"
              if d50 else "Plan comparison on held-out scenarios")
    cmp_cols = [("method", "Method", {}), ("expected_total_cost", "E[cost] $/day", {"nd": 0}),
                ("total_cost_se", "SE", {"nd": 1}), ("diff_vs_ref", "vs stochastic", {"nd": 1}),
                ("diff_vs_ref_se", "paired SE", {"nd": 1}), ("service_level", "Service", {"nd": 2, "pct": True}),
                ("prob_any_shortfall", "P(shortfall)", {"nd": 1, "pct": True}), ("vehicles", "Vehicles", {}),
                ("ev_vehicles", "EV", {}), ("utilization", "Utilisation", {"nd": 0, "pct": True})]
    plan_cols = [("vehicle_type", "Vehicle type", {}), ("zone", "Zone", {}), ("vehicles", "Vehicles", {})]
    stress_cols = [("case", "Case", {}), ("expected_total_cost", "E[cost] $/day", {"nd": 0}),
                   ("total_cost_se", "SE", {"nd": 1}), ("service_level", "Service", {"nd": 2, "pct": True}),
                   ("prob_any_shortfall", "P(shortfall)", {"nd": 1, "pct": True})]
    fr_cols = [("penalty_per_unit", "Penalty $/unit", {"nd": 0}), ("operating_cost", "Operating $/day", {"nd": 0}),
               ("service_level", "Service", {"nd": 2, "pct": True}), ("vehicles", "Vehicles", {}),
               ("ev_vehicles", "EV", {}), ("status", "Solver", {}), ("pareto", "Pareto", {})]
    ev_cols = [("ev_fixed_cost_multiplier", "EV fixed-cost x", {"nd": 2}), ("ev_vehicles", "EV units", {}),
               ("ev_vans", "EV vans", {}), ("vehicles", "Vehicles", {}),
               ("expected_total_cost", "E[cost] $/day", {"nd": 0}), ("status", "Solver", {})]
    dm_cols = [("demand_multiplier", "Demand x", {"nd": 1}), ("vehicles", "Vehicles", {}),
               ("ev_vehicles", "EV", {}), ("fixed_cost", "Fixed $/day", {"nd": 0}),
               ("expected_total_cost", "E[cost] $/day", {"nd": 0}), ("service_level", "Service",
                                                                     {"nd": 2, "pct": True})]
    bm_cols = [("instance", "Instance", {}), ("i1_vehicles", "I1 veh", {}), ("i1_distance", "I1 dist", {}),
               ("vehicles", "Veh", {}), ("distance_double", "Dist (double)", {}),
               ("distance_trunc1", "Dist (trunc 1dp)", {"nd": 1}), ("ref_vehicles", "Ref veh", {}),
               ("ref_distance", "Ref dist", {}), ("ref_convention", "Ref convention", {}),
               ("ref_source", "Source", {}), ("gap_pct", "Gap %", {}),
               ("gap_vs_optimal_trunc1_pct", "Gap vs optimum (trunc1) %", {}), ("validator", "Validator", {}),
               ("runtime_s", "s", {"nd": 1})]
    clean_cols = [("table", "Table", {}), ("rule", "Rule", {}), ("action", "Action", {}), ("rows", "Rows", {})]
    sv = rec["solver"]
    cross = result["extensive_vs_benders"]
    toy = result["toy_proof"]
    alerts = "".join(f"<li><b>{html.escape(a['severity'])}</b> {html.escape(a['signal'])}: "
                     f"{html.escape(str(a['detail']))}</li>" for a in result["alerts"]) or "<li>none</li>"
    notes = "".join(f"<li>{html.escape(n)}</li>" for n in rec["notes"]) or "<li>none</li>"
    assum = "".join(f"<li>{html.escape(a)}</li>" for a in rec["assumptions"])
    slack = rec["constraint_slack"]
    slack_rows = ([{"constraint": f"availability {k}", "slack": v} for k, v in slack["availability"].items()]
                  + [{"constraint": f"charger hours {k}", "slack": v} for k, v in slack["charger_hours"].items()]
                  + [{"constraint": "drivers", "slack": slack["drivers"]}]
                  + [{"constraint": f"capacity - P90 {k}", "slack": v}
                     for k, v in slack["capacity_minus_p90"].items()])
    status_cls = "dec" if rec["is_optimal"] else "dec warn"
    g90_line = (f"The greedy P90 baseline costs ${g90['diff_vs_ref']:,.1f}/day more (paired SE "
                f"{g90['diff_vs_ref_se']:.1f})." if g90 else "")
    fr_title = "Frontier not run"
    par = sorted([r for r in result["frontier"] if r["pareto"]], key=lambda r: r["service_level"])
    if len(par) >= 2:
        fr_title = (f"Raising service from {100 * par[0]['service_level']:.1f}% to "
                    f"{100 * par[-1]['service_level']:.1f}% adds "
                    f"${par[-1]['operating_cost'] - par[0]['operating_cost']:,.0f}/day of operating cost")
    ev_rows = result["sensitivity_ev_cost"]
    ev_title = "EV share responds to EV fixed cost" if ev_rows else "Sensitivity not run"
    if ev_rows:
        lo, hi = ev_rows[0], ev_rows[-1]
        ev_title = (f"EV units fall from {lo['ev_vehicles']} to {hi['ev_vehicles']} as EV fixed cost rises "
                    f"from x{lo['ev_fixed_cost_multiplier']:g} to x{hi['ev_fixed_cost_multiplier']:g}")
    bm_rows = result["routing"]
    bm_title = "Routing benchmark not run (no Solomon files found)"
    if bm_rows:
        mx = max((r.get("gap_pct", 0) for r in bm_rows if r.get("comparable", True)), default=0.0)
        same = sum(r.get("vehicle_diff") == 0 for r in bm_rows)
        bm_title = (f"Distance gap to the literature is at most {mx:.2f}% on {len(bm_rows)} Solomon instances; "
                    f"vehicle count matches on {same}/{len(bm_rows)}")
    page = f"""<!DOCTYPE html><html lang=en><head><meta charset=UTF-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Fleet optimisation report {result['run_id']}</title>
<style>body{{font:15px/1.5 Archivo,Arial,system-ui,sans-serif;color:{INK};max-width:960px;margin:40px auto;padding:0 20px}}
h1{{font-size:clamp(24px,4vw,36px);margin:0 0 4px}}h2{{font-size:20px;margin:32px 0 6px;border-top:1px solid {LIGHT};padding-top:14px}}
.dec{{border-left:4px solid {BLUE};padding:8px 14px;margin:20px 0}}.warn{{border-left-color:{RED}}}
table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border-bottom:1px solid {LIGHT};padding:5px 6px;text-align:left}}
.num{{text-align:right;font-family:'IBM Plex Mono',Consolas,monospace;font-variant-numeric:tabular-nums}}.fail{{color:{RED}}}
img{{max-width:100%}}small{{color:{GREY}}}</style></head><body>
<h1>Fleet mix optimisation and routing validation</h1>
<small>run {result['run_id']} - {result['created_at']} - v{result['package_version']} - scenario {rec['scenario_id']}</small>
<div class="{status_cls}"><b>{html.escape(rec['status'])}</b> - {html.escape(rec['label'])}.
Recommended plan: {stoch['vehicles']} vehicles ({stoch['ev_vehicles']} EV), expected ${stoch['expected_total_cost']:,.0f}/day
on {result['config']['scenarios']['n_out_of_sample']:,} held-out demand scenarios, service level {100 * stoch['service_level']:.2f}%.
{html.escape(g90_line)} <br><small>{html.escape(rec['approval']['note'])}</small></div>
<p><small>Synthetic, illustrative network and costs. Simulated $ figures are model outputs, not realised savings.</small></p>
<h2>{html.escape(t_comp)}</h2>{img('comparison', 'Plan comparison')}
<small>Source: run {result['run_id']}; every plan scored on the same held-out Monte Carlo scenarios (common random numbers).</small>
{_table(comp, cmp_cols)}
<h2>Recommended plan</h2>{_table(rec['plan'], plan_cols)}
<h3>Objective breakdown (held-out scenarios)</h3>
<p>Fixed ${rec['objective_breakdown']['fixed_cost']:,.0f} + variable ${rec['objective_breakdown']['variable_cost']:,.0f}
+ unmet-unit penalty ${rec['objective_breakdown']['penalty_cost']:,.0f} = ${rec['objective_breakdown']['expected_total_cost']:,.0f}/day
(SE {rec['objective_breakdown']['total_cost_se']:.1f}); expected unmet {rec['objective_breakdown']['expected_unmet_units']:.1f} units/day.</p>
<h3>Constraint slack</h3>{_table(slack_rows, [('constraint', 'Constraint', {}), ('slack', 'Slack', {'nd': 1})])}
<h3>Solver</h3><p>{html.escape(str(sv['method']))}: status {html.escape(str(sv['status']))}, in-sample objective
{_f(sv['objective_in_sample'])}, bound {_f(sv['best_bound'])}, gap {_f(sv['gap'], 6)}, {sv['iterations_or_nodes']} iterations,
{_f(sv['runtime_s'], 1)} s (limit {_f(sv['time_limit_s'], 0)} s).
Cross-check on {cross['scenarios']} scenarios: extensive-form B&amp;B {html.escape(str(cross['extensive_status']))}
({cross['extensive_nodes']} nodes, {_f(cross['extensive_runtime_s'], 1)} s) vs Benders {html.escape(str(cross['benders_status']))}
({_f(cross['benders_runtime_s'], 1)} s): relative objective difference {_f(cross['relative_difference'], 8)}.
Toy instance: brute force {_f(toy['brute_force_objective'])} = B&amp;B {_f(toy['bnb_objective'])} = Benders
{_f(toy['benders_objective'])} (match: {_f(toy['match'])}).</p>
<h3>Notes and alerts</h3><ul>{notes}</ul><ul>{alerts}</ul>
<h2>{html.escape(fr_title)}</h2>{img('frontier', 'Cost vs service frontier')}
<small>Source: run {result['run_id']}; each point re-optimises with a different unmet-unit penalty, scored on held-out scenarios.</small>
{_table(result['frontier'], fr_cols)}
<h2>{html.escape(ev_title)}</h2>{img('sensitivity', 'EV fixed cost sensitivity')}
<small>Source: run {result['run_id']}; Benders re-solve per multiplier.</small>{_table(ev_rows, ev_cols)}
<h3>Demand +20%</h3>{_table(result['sensitivity_demand'], dm_cols)}
<h2>Stress tests of the recommended plan (plan fixed, world perturbed)</h2>{_table(result['stress'], stress_cols)}
<h2>{html.escape(bm_title)}</h2>{_table(bm_rows, bm_cols)}
<small>Gap is measured against the reference under its own distance convention: 'trunc1' rows are Solomon's published
optima (exact methods, distance minimisation, arcs truncated to one decimal; KDMSS = Kohl et al. 1999); 'double' rows are
SINTEF best-known (vehicles first, then distance, double precision; RT = Rochat &amp; Taillard 1995, H = Homberger 2000).
Every solution is re-checked by an independent validator.</small>
{('<h3>Route map: ' + html.escape(map_name) + ' (longest route highlighted)</h3>' + img('route_map', 'Route map')) if map_name else ''}
<h2>Data cleaning log</h2>{_table(rec['cleaning_log'], clean_cols)}
<h2>Assumptions</h2><ul>{assum}</ul>
<p><small>Prediction vs optimisation: the demand quantiles are forecasts (inputs); the optimiser chooses the fleet against
the whole forecast distribution, so forecast uncertainty enters through the scenarios. A biased or over-confident forecast
moves the plan; re-run when forecasts change. Human approval is required before dispatch.</small></p>
</body></html>"""
    (run_dir / "report.html").write_text(page, encoding="utf-8")
    md = [f"# Fleet optimisation report - run `{result['run_id']}`", "",
          f"**{rec['status']}** - {rec['label']}. {g90_line}", "", f"## {t_comp}", ""]
    md += _md_table(comp, cmp_cols) + ["", "![comparison](comparison.png)", "", "## Recommended plan", ""]
    md += _md_table(rec["plan"], plan_cols) + ["", "## Stress tests", ""] + _md_table(result["stress"], stress_cols)
    if result["frontier"]:
        md += ["", f"## {fr_title}", ""] + _md_table(result["frontier"], fr_cols) + ["", "![frontier](frontier.png)"]
    if ev_rows:
        md += ["", f"## {ev_title}", ""] + _md_table(ev_rows, ev_cols)
    if result["sensitivity_demand"]:
        md += ["", "## Demand +20%", ""] + _md_table(result["sensitivity_demand"], dm_cols)
    md += ["", f"## {bm_title}", ""] + _md_table(bm_rows, bm_cols)
    md += ["", "## Cleaning log", ""] + _md_table(rec["cleaning_log"], clean_cols)
    md += ["", "Synthetic, illustrative costs; simulated figures are not realised savings. Dispatch needs approval."]
    (run_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
