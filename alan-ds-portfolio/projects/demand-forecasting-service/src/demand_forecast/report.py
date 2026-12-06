"""Self-contained HTML + Markdown report (charts embedded as base64 PNG; greys + one blue highlight)."""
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
NICE = {"seasonal_naive": "Seasonal naive (baseline)", "ets": "ETS damped Holt-Winters",
        "dynreg": "Seasonal AR / dynamic regression", "gbm": "Global GBM (hist trees)"}


def _style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GREY)
    ax.spines["bottom"].set_color(GREY)
    ax.tick_params(colors=INK, labelsize=8)


def _png(fig) -> bytes:
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def chart_backtest(bt: pd.DataFrame, base: pd.DataFrame, node: str, champ: str) -> bytes:
    d = bt[bt["node"] == node].sort_values("date")
    b = base[base["node"] == node].sort_values("date")
    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=150)
    x = pd.to_datetime(d["date"])
    ax.fill_between(x, d["q10"], d["q90"], color=BLUE, alpha=0.15, lw=0, label="P10-P90 (conformal)")
    ax.plot(pd.to_datetime(b["date"]), b["yhat"], color=GREY, lw=0.8, ls=":", label="Seasonal naive")
    ax.plot(x, d["q50"], color=BLUE, lw=1.4, label=f"{NICE.get(champ, champ)} P50")
    ax.plot(x, d["y"], color=INK, lw=0.9, label="Actual")
    for o in pd.to_datetime(d["origin_date"].unique()):
        ax.axvline(o, color=LIGHT, lw=0.7)
    ax.set_ylabel("units / day")
    _style(ax)
    ax.legend(frameon=False, fontsize=7, ncol=4, loc="upper left")
    return _png(fig)


def chart_horizon(by_h: pd.DataFrame, champ: str) -> bytes:
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=150)
    for m, g in by_h.groupby("model"):
        g = g.sort_values("h")
        col = BLUE if m == champ else (INK if m == "seasonal_naive" else LIGHT)
        ls = ":" if m == "seasonal_naive" else "-"
        ax.plot(g["h"], g["mase"], color=col, lw=1.8 if m == champ else 1.0, ls=ls, label=NICE.get(m, m))
    ax.set_xlabel("horizon (days ahead)")
    ax.set_ylabel("MASE (store level)")
    _style(ax)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    return _png(fig)


def chart_cost(curve: pd.DataFrame, champ: str, cr: float) -> bytes:
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=150)
    for m, g in curve.groupby("model"):
        g = g.sort_values("tau")
        col = BLUE if m == champ else GREY
        ax.plot(g["tau"], g["mean_cost"], color=col, lw=1.6, marker="o", ms=3, label=NICE.get(m, m))
    ax.axvline(cr, color=INK, lw=0.8, ls="--")
    ax.text(cr, ax.get_ylim()[1], f" critical ratio {cr:.2f}", fontsize=7, va="top", color=INK)
    ax.set_xlabel("staffing quantile tau")
    ax.set_ylabel("simulated cost per store-day")
    _style(ax)
    ax.legend(frameon=False, fontsize=7)
    return _png(fig)


def chart_peak(bt: pd.DataFrame, case: dict) -> bytes | None:
    if not case.get("days"):
        return None
    node = case["days"][0]["node"]
    day = pd.Timestamp(case["days"][0]["date"])
    d = bt[(bt["node"] == node)].copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d[(d["date"] >= day - pd.Timedelta(days=21)) & (d["date"] <= day + pd.Timedelta(days=21))].sort_values("date")
    fig, ax = plt.subplots(figsize=(9, 2.8), dpi=150)
    ax.fill_between(d["date"], d["q10"], d["q90"], color=BLUE, alpha=0.15, lw=0, label="P10-P90")
    ax.plot(d["date"], d["q50"], color=BLUE, lw=1.2, label="P50")
    ax.plot(d["date"], d["y"], color=INK, lw=0.9, label="Actual")
    fl = [pd.Timestamp(x["date"]) for x in case["days"] if x["node"] == node]
    yy = d.set_index("date").loc[[f for f in fl if f in set(d["date"])], "y"]
    ax.scatter(yy.index, yy.values, color=RED, s=14, zorder=3, label="Unexplained peak")
    ax.set_title(node, fontsize=8, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=7, ncol=4)
    return _png(fig)


def _f(v, nd=3, pct=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:.1%}" if pct else f"{v:,.{nd}f}"


def _table(df: pd.DataFrame, cols: list[tuple[str, str, str]]) -> str:
    """cols: (column, header, format) with format in {'', 'pct', 'n0', 'n2', 'n3'}."""
    th = "".join(f"<th{' class=num' if f else ''}>{html.escape(h)}</th>" for _, h, f in cols)
    trs = []
    for _, r in df.iterrows():
        tds = []
        for c, _h, f in cols:
            v = r[c]
            if f == "pct":
                s = _f(float(v), pct=True)
            elif f.startswith("n"):
                s = _f(float(v), int(f[1:]))
            else:
                s = html.escape(str(NICE.get(v, v)))
            tds.append(f"<td{' class=num' if f else ''}>{s}</td>")
        trs.append("<tr>" + "".join(tds) + "</tr>")
    return f"<table><tr>{th}</tr>{''.join(trs)}</table>"


def _md_table(df: pd.DataFrame, cols: list[tuple[str, str, str]]) -> list[str]:
    lines = ["| " + " | ".join(h for _, h, _ in cols) + " |",
             "|" + "|".join("---:" if f else "---" for _, _, f in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c, _h, f in cols:
            v = r[c]
            cells.append(_f(float(v), pct=True) if f == "pct" else _f(float(v), int(f[1:])) if f.startswith("n")
                         else str(NICE.get(v, v)))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def write_report(result: dict, tables: dict, run_dir: Path) -> None:
    gate, cap, mon, fcs = result["gate"], result["capacity"], result["monitoring"], result["failure_cases"]
    champ = gate["champion"]
    cr = cap["critical_ratio"]
    bts, bbs = tables["backtest_store_champion"], tables["backtest_store_baseline"]
    node = bts.groupby("node")["y"].sum().idxmax()
    pngs = {"backtest": chart_backtest(bts, bbs, node, champ),
            "horizon": chart_horizon(tables["metrics_by_horizon"], champ),
            "cost": chart_cost(tables["cost_curve"], champ, cr)}
    pk = chart_peak(bts, fcs["unexpected_peak"])
    if pk:
        pngs["peak"] = pk
    for k, v in pngs.items():
        (run_dir / f"{k}.png").write_bytes(v)
    b64 = {k: base64.b64encode(v).decode() for k, v in pngs.items()}

    mcols = [("model", "Model", ""), ("mase", "MASE", "n3"), ("wape", "WAPE", "pct"), ("bias", "Bias", "pct"),
             ("pinball", "Scaled pinball", "n3"), ("coverage_80", "P10-P90 coverage", "pct"),
             ("p90_hit", "P90 hit rate", "pct")]
    bm = tables["metrics_by_model"]
    champ_row = bm[bm["model"] == champ].iloc[0]
    base_row = bm[bm["model"] == "seasonal_naive"].iloc[0]
    pol = cap["policies"]["policies"]
    ref = pol["seasonal_naive_point"]["mean_cost"]
    opt = pol["champion_cost_optimal"]
    p50 = pol["champion_p50"]
    eval_ = result["backtest"]["evaluated_origins"]
    head = (f"Release gate: <b>{html.escape(NICE.get(champ, champ))}</b>"
            f"{' (fallback to baseline)' if gate['fallback'] else ''}. {html.escape(gate['reason'])}.")
    savings = (f"Staffing each store-day to the P{cr * 100:g} demand quantile of the champion cost "
               f"{_f(opt['mean_cost'], 0)} per store-day in the simulation, vs {_f(ref, 0)} for seasonal-naive point "
               f"staffing (difference {_f(opt['diff_vs_reference'], 0)}, 95% CI {_f(opt['diff_ci95'][0], 0)} to "
               f"{_f(opt['diff_ci95'][1], 0)}) and {_f(p50['mean_cost'], 0)} for P50 staffing. Costs are SIMULATED "
               f"with illustrative rates ({_f(cap['cost_under_per_hour'], 0)}/hour short, "
               f"{_f(cap['cost_over_per_hour'], 0)}/idle hour).")
    clog = tables["cleaning_log"]
    pv = pd.DataFrame(result["planted_vs_found"] or [])
    pol_df = pd.DataFrame([{"policy": k, "mean": v["mean_cost"], "diff": v.get("diff_vs_reference", 0.0),
                            "lo": v.get("diff_ci95", [0, 0])[0], "hi": v.get("diff_ci95", [0, 0])[1]}
                           for k, v in pol.items()])
    rec = tables["reconciliation"]
    rec_champ = rec[(rec["model"] == (champ if champ != "seasonal_naive" else rec["model"].iloc[0]))]
    rec_piv = rec_champ.pivot(index="recon", columns="level", values="mase").reset_index()
    lv_cols = [c for c in ("total", "state", "store", "store_cat") if c in rec_piv.columns]
    peak = tables["metrics_by_peak"].copy()
    peak["segment"] = np.where(peak["peak"].astype(bool), "calendar peak days", "non-peak days")
    cold = pd.DataFrame(fcs["cold_start"])
    drift = pd.DataFrame(mon["input_drift"])
    acc = pd.DataFrame(mon["rolling_accuracy"])
    up = fcs["unexpected_peak"]
    plan = tables["capacity_recommendations"].head(14)

    css = (f"body{{font:15px/1.5 Archivo,Arial,system-ui,sans-serif;color:{INK};max-width:960px;margin:40px auto;"
           f"padding:0 20px}}h1{{font-size:clamp(24px,4vw,36px);margin:0 0 4px}}h2{{margin-top:36px;"
           f"border-top:1px solid {LIGHT};padding-top:14px;font-size:20px}}.dec{{border-left:4px solid {BLUE};"
           f"padding:8px 14px;margin:20px 0}}table{{border-collapse:collapse;width:100%;font-size:13px}}"
           f"td,th{{border-bottom:1px solid {LIGHT};padding:5px 8px;text-align:left}}.num{{text-align:right;"
           f"font-family:'IBM Plex Mono',Consolas,monospace;font-variant-numeric:tabular-nums}}"
           f"img{{max-width:100%}}small{{color:{GREY}}}.bad{{color:{RED}}}")
    src = f"<small>Source: run {result['run_id']}, rolling-origin backtest, evaluated origins {eval_[0]} to {eval_[-1]}.</small>"
    cov = champ_row.get("coverage_80", float("nan"))
    parts = [f"""<!DOCTYPE html><html lang=en><head><meta charset=UTF-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>Demand forecast report {result['run_id']}</title>
<style>{css}</style></head><body>
<h1>Daily demand forecast and capacity plan</h1>
<small>run {result['run_id']} - {result['created_at']} - v{result['package_version']} - synthetic M5-schema data (no real company data)</small>
<div class=dec>{head}<br>{savings}</div>
<h2>Accuracy: champion vs baseline (store level, {len(eval_)} evaluated origins x {result['backtest']['horizon']} days)</h2>
{_table(bm, mcols)}
{src}
<h2>Backtest: the P10-P90 band covers {_f(cov, pct=True)} of store-days (target 80%)</h2>
<img alt="Backtest" src="data:image/png;base64,{b64['backtest']}">
<small>Store {html.escape(node)}; grey verticals are forecast origins. Quantiles calibrated only on earlier origins.</small>
<h2>Accuracy by horizon: MASE {_f(champ_row['mase'])} vs {_f(base_row['mase'])} for seasonal naive</h2>
<img alt="MASE by horizon" src="data:image/png;base64,{b64['horizon']}">
{src}
<h2>Release gate</h2>
<p>Gate level: {html.escape(result['config']['gate']['level'])}; a candidate must beat seasonal naive on MASE and
scaled pinball by at least {gate['min_improvement']:.0%}, else production falls back to seasonal naive.</p>
{_table(pd.DataFrame([{'model': k, **v} for k, v in gate['candidates'].items()]),
        [('model', 'Candidate', ''), ('mase_vs_baseline', 'MASE vs baseline', 'pct'),
         ('pinball_vs_baseline', 'Pinball vs baseline', 'pct')])}
<p>Passes: {', '.join(f"{html.escape(k)}={'yes' if v['passes'] else 'no'}" for k, v in gate['candidates'].items())}</p>
<h2>Peak vs non-peak days</h2>
{_table(peak, [('model', 'Model', ''), ('segment', 'Days', ''), ('n', 'Rows', 'n0'), ('mase', 'MASE', 'n3'),
                ('wape', 'WAPE', 'pct'), ('bias', 'Bias', 'pct'), ('p90_hit', 'P90 hit', 'pct')])}
<h2>Hierarchy reconciliation ({html.escape(NICE.get(rec_champ['model'].iloc[0], ''))}, MASE by level)</h2>
{_table(rec_piv, [('recon', 'Method', '')] + [(c, c, 'n3') for c in lv_cols])}
<small>Max coherence error (units): {', '.join(f'{k}={v:.2g}' for k, v in result['metrics']['coherence_max_abs_error'].items())}.
Reconciled methods are coherent by construction (bottom = max(G yhat, 0), all levels = S bottom).</small>
<h2>Capacity decision: staff to the P{cr * 100:g} quantile (critical ratio {cr:.2f})</h2>
<img alt="Cost curve" src="data:image/png;base64,{b64['cost']}">
<small>SIMULATED operating cost on backtest actuals; illustrative cost rates from config. Lowest point on the grid:
tau = {cap['best_tau_on_grid']:.2f}.</small>
{_table(pol_df, [('policy', 'Policy', ''), ('mean', 'Mean cost / store-day', 'n0'),
                  ('diff', 'Diff vs SN point', 'n0'), ('lo', 'CI 2.5%', 'n0'), ('hi', 'CI 97.5%', 'n0')])}
<small>Paired block bootstrap over {cap['policies']['n_blocks']} origin x store blocks ({result['config']['capacity']['n_boot']} draws).</small>
<h2>Batch forecast and staffing recommendation (first rows)</h2>
{_table(plan, [('node', 'Store', ''), ('target_date', 'Date', ''), ('horizon', 'h', 'n0'),
               ('p50_units', 'P50 units', 'n0'), ('demand_units_q', f'P{cr * 100:g} units', 'n0'),
               ('labour_hours', 'Hours', 'n1'), ('headcount', 'Headcount', 'n0')])}
<small>Model version {html.escape(result['forecast']['model_version'])}; registry round-trip identical:
{result['forecast']['registry_roundtrip_identical']}. Cold-start stores use the hierarchy-share fallback.</small>
<h2>Data cleaning (counts per rule)</h2>
{_table(clog, [('rule', 'Rule', ''), ('count', 'Count', 'n0'), ('action', 'Action', '')])}"""]
    if len(pv):
        parts.append("<p>Planted vs found (synthetic data with known issues):</p>" + _table(
            pv.fillna(-1), [("issue", "Planted issue", ""), ("planted", "Planted", "n0"), ("found", "Cells found", "n0")])
            + "<small>-1 = count not planted directly (duplicates/gaps expand to item-days).</small>")
    parts.append(f"""<h2>Monitoring</h2>
<p>Freshness: {mon['freshness']['days_stale']} days stale (max {mon['freshness']['max_staleness_days']}) -
{'ok' if mon['freshness']['ok'] else '<span class=bad>ALERT</span>'}.</p>
{_table(drift, [('feature', 'Input', ''), ('psi', 'PSI', 'n3'), ('status', 'Status', '')])}
{_table(acc, [('origin_date', 'Origin', ''), ('champion_mase', 'Champion MASE', 'n3'),
              ('baseline_mase', 'Baseline MASE', 'n3'), ('status', 'Status', '')]) if len(acc) else ''}
<p>Alerts (budget {mon['budget']}): {'; '.join(html.escape(a['message']) for a in mon['alerts']) or 'none'}
{f"(+{mon['suppressed']} suppressed)" if mon['suppressed'] else ''}</p>
<h2>Failure case 1: an unexpected peak</h2>
<p>{up['n_flagged_store_days']} store-days exceeded 1.25 x P90 on a non-calendar day. WAPE on those days
{_f(up['wape_flagged_days'], pct=True)} vs {_f(up['wape_other_days'], pct=True)} elsewhere; bias
{_f(up['bias_flagged_days'], pct=True)}. {up['bottom_cells_capped_in_training']} bottom-node training cells on those
days were capped by the surge rule.</p>""")
    if "peak" in b64:
        parts.append(f'<img alt="Unexpected peak" src="data:image/png;base64,{b64["peak"]}">')
    parts.append(f"<p>{html.escape(up['recovery'])}</p>")
    parts.append("<h2>Failure case 2: a cold-start store</h2>")
    if len(cold):
        parts.append(_table(cold, [("store", "Store", ""), ("origin_date", "Origin", ""),
                                   ("history_days", "History days", "n0"), ("method", "Method", ""),
                                   ("wape", "WAPE", "pct"), ("bias", "Bias", "pct")]))
    parts.append("""<p>Recovery: a store with less than the minimum history is kept out of the reconciled hierarchy
and forecast as (its share of the state's demand over the last whole weeks) x (the champion's state forecast),
with store-level conformal residual quantiles. It joins the hierarchy once it has the minimum history at the
first backtest origin.</p>
<h2>What this means for the decision, and caveats</h2>
<ul><li>Use the champion's cost-optimal quantile, not the median, for staffing when a short hour costs more than an
idle hour; the curve shows how cost changes if the cost ratio is mis-specified.</li>
<li>The data are synthetic with a known generator; real demand has effects that are not simulated (weather,
competitor actions, substitution). Results show the method and the controls, not real-world accuracy.</li>
<li>Savings are simulated with illustrative cost rates, not realised impact. Headcount rounding is not in the
simulated cost.</li><li>Quantiles are per node and are not coherent across levels (quantiles do not add).</li></ul>
</body></html>""")
    (run_dir / "report.html").write_text("\n".join(parts), encoding="utf-8")

    md = [f"# Demand forecast report - run `{result['run_id']}`", "",
          f"**Release gate:** {NICE.get(champ, champ)}{' (fallback)' if gate['fallback'] else ''} - {gate['reason']}.",
          "", savings.replace("<b>", "").replace("</b>", ""), "",
          f"## Accuracy (store level, evaluated origins {eval_[0]} to {eval_[-1]})", ""]
    md += _md_table(bm, mcols)
    md += ["", "![Backtest](backtest.png)", "", "![MASE by horizon](horizon.png)", "", "## Capacity", "",
           f"Critical ratio {cr:.2f}; simulated mean cost per store-day by policy:", ""]
    md += _md_table(pol_df, [("policy", "Policy", ""), ("mean", "Mean cost", "n0"), ("diff", "Diff vs SN", "n0"),
                             ("lo", "CI low", "n0"), ("hi", "CI high", "n0")])
    md += ["", "![Cost curve](cost.png)", "", "## Cleaning log", ""]
    md += _md_table(clog, [("rule", "Rule", ""), ("count", "Count", "n0"), ("action", "Action", "")])
    md += ["", "## Failure cases", "", f"- Unexpected peak: {up['n_flagged_store_days']} store-days flagged; WAPE "
           f"{_f(up['wape_flagged_days'], pct=True)} on them vs {_f(up['wape_other_days'], pct=True)} elsewhere."]
    if len(cold):
        for r in cold.itertuples():
            md.append(f"- Cold start {r.store} at {r.origin_date} ({r.history_days} days): {r.method} WAPE "
                      f"{_f(r.wape, pct=True)}")
    md += ["", "Synthetic data; simulated costs; not real-world impact."]
    (run_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
