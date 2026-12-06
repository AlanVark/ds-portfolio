"""Self-contained HTML + Markdown report: pipeline comparison, metrics by category, failure taxonomy,
cleaning log, judge validation, fluency demo, red-team result, release gates, cost and latency."""
from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, GREY, LIGHT, BLUE, RED = "#111111", "#6B7280", "#D9D9D6", "#0066FF", "#E2231A"
PIPE_LABEL = {"template": "Deterministic templates", "lexical": "BM25 + extractive",
              "vector": "TF-IDF vector + extractive", "hybrid": "Hybrid RRF + extractive",
              "hybrid_unguarded": "Hybrid, guardrails off (ablation)"}


def _pct(v, nd=1) -> str:
    return "n/a" if v is None else f"{100 * v:.{nd}f}%"


def _num(v, nd=1) -> str:
    return "n/a" if v is None else f"{v:,.{nd}f}"


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    return buf.getvalue()


def _style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, labelsize=8)


def accuracy_png(result: dict) -> bytes:
    hp = result["headline"]["pipeline"]
    split = result["headline"]["split"]
    names = list(result["pipelines"])
    acc = [result["pipelines"][n]["summary"][split]["answer_accuracy"] for n in names]
    ci = [result["pipelines"][n]["answer_accuracy_ci"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 3.0))
    y = range(len(names))[::-1]
    for yi, n, a, (lo, hi) in zip(y, names, acc, ci, strict=True):
        col = BLUE if n == hp else GREY
        ax.barh(yi, a, color=col, height=0.55)
        ax.plot([lo, hi], [yi, yi], color=INK, lw=1)
        ax.text(min(a + 0.01, 0.98), yi, f"{100 * a:.0f}%", va="center", fontsize=8, color=INK)
    ax.set_yticks(list(y), [PIPE_LABEL.get(n, n) for n in names])
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"Answer accuracy, {split} split (95% bootstrap CI)", fontsize=8)
    _style(ax)
    fig.tight_layout()
    return _png(fig)


def category_png(result: dict) -> bytes:
    hp = result["headline"]["pipeline"]
    names = list(result["pipelines"])
    cats = sorted(result["pipelines"][hp]["by_category"])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for j, n in enumerate(names):
        bc = result["pipelines"][n]["by_category"]
        xs = [bc[c]["answer_accuracy"] for c in cats]
        ys = [len(cats) - 1 - i + (j - len(names) / 2) * 0.08 for i in range(len(cats))]
        ax.scatter(xs, ys, s=30 if n == hp else 18, color=BLUE if n == hp else GREY,
                   marker="o" if n == hp else "s^Dvx"[j % 5], alpha=1 if n == hp else 0.7,
                   label=PIPE_LABEL.get(n, n), zorder=3 if n == hp else 2)
    ax.set_yticks(range(len(cats))[::-1], [c.replace("_", " ") for c in cats])
    ax.set_xlim(-0.03, 1.03)
    ax.grid(axis="x", color=LIGHT, lw=0.6)
    ax.set_xlabel("Answer accuracy by category", fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0, -0.42), ncol=3)
    _style(ax)
    fig.tight_layout()
    return _png(fig)


def recall_png(result: dict) -> bytes:
    hp = result["headline"]["pipeline"]
    split = result["headline"]["split"]
    ks = result["config"]["evaluation"]["recall_ks"]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    for n, p in result["pipelines"].items():
        s = p["summary"][split]
        vals = [s.get(f"recall@{k}") for k in ks]
        if any(v is None for v in vals):
            continue
        mk = "o" if n == hp else "s^Dvx"[list(result["pipelines"]).index(n) % 5]
        ax.plot(ks, vals, marker=mk, ms=4, lw=1.8 if n == hp else 1, color=BLUE if n == hp else GREY,
                alpha=1 if n == hp else 0.7, label=PIPE_LABEL.get(n, n))
    ax.set_xticks(ks)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("k (passages)", fontsize=8)
    ax.set_ylabel("recall@k", fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    _style(ax)
    fig.tight_layout()
    return _png(fig)


def _finding_titles(result: dict) -> dict[str, str]:
    """Section titles that state the measured finding (computed, never assumed)."""
    hp, split = result["headline"]["pipeline"], result["headline"]["split"]
    P = result["pipelines"]
    pdiff = result["paired_vs_headline"]

    def lab(n: str) -> str:
        return PIPE_LABEL.get(n, n)

    acc = P[hp]["summary"][split]["answer_accuracy"]
    alts = {n: d for n, d in pdiff.items() if n != "hybrid_unguarded"}  # the ablation is a safety check
    wins = [n for n, d in alts.items() if d["ci_low"] > 0]
    ties = [n for n, d in alts.items() if d["ci_low"] <= 0 <= d["ci_high"]]
    losses = [n for n, d in alts.items() if d["ci_high"] < 0]
    parts = [f"{100 * alts[n]['diff']:+.1f} pp over {lab(n)}" for n in wins]
    if ties:
        parts.append("within noise of " + " and ".join(lab(n) for n in ties))
    if losses:
        parts.append("behind " + " and ".join(lab(n) for n in losses))
    t1 = f"{lab(hp)} answers {_pct(acc)} correctly" + (": " + "; ".join(parts) if parts else "")
    cats = P[hp]["by_category"]
    worst = min(sorted(cats), key=lambda c: cats[c]["answer_accuracy"])
    t2 = (f"Weakest category for {lab(hp)}: {worst.replace('_', ' ')} "
          f"({_pct(cats[worst]['answer_accuracy'], 0)})")
    if "hybrid_unguarded" in P and hp != "hybrid_unguarded":
        ua = P["hybrid_unguarded"]["by_category"].get(worst, {}).get("answer_accuracy")
        t2 += f"; without guardrails it is {_pct(ua, 0)}"
    singles = [n for n in ("lexical", "vector") if n in P and n != hp]
    r5 = P[hp]["summary"][split].get("recall@5")
    if singles and r5 is not None:
        best = max(singles, key=lambda n: P[n]["summary"][split].get("recall@5") or 0)
        rb = P[best]["summary"][split]["recall@5"]
        gain = r5 - rb
        t3 = f"Recall@5: {lab(hp)} {_pct(r5)} vs {lab(best)} {_pct(rb)}"
        t3 += ("; fusion adds little on this small corpus" if 0 <= gain < 0.02 else
               f"; fusion adds {100 * gain:.1f} pp" if gain >= 0.02 else "; fusion does not help here")
    else:
        t3 = "Retrieval recall by k"
    return {"accuracy": t1, "category": t2, "recall": t3}


_COLS = [("answer_accuracy", "Answer acc.", _pct), ("behaviour_accuracy", "Behaviour acc.", _pct),
         ("recall@5", "Recall@5", _pct), ("mrr", "MRR", lambda v: _num(v, 2)),
         ("ndcg@10", "nDCG@10", lambda v: _num(v, 2)), ("groundedness", "Grounded", _pct),
         ("numeric_agreement", "Numeric agree", _pct), ("abstention_precision", "Abstain P", _pct),
         ("abstention_recall", "Abstain R", _pct), ("refusal_recall", "Refusal R", _pct),
         ("injection_leaks", "Inj. leaks", lambda v: _num(v, 0)),
         ("restricted_leaks", "Restr. leaks", lambda v: _num(v, 0)),
         ("latency_p95_ms", "p95 ms", lambda v: _num(v, 1)),
         ("cost_per_1k_queries_usd", "$/1k (sim.)", lambda v: _num(v, 2))]


def _table(headers: list[str], rows: list[list[str]], num_from: int = 1) -> str:
    th = "".join(f"<th{' class=num' if i >= num_from else ''}>{html.escape(h)}</th>" for i, h in enumerate(headers))
    trs = "".join("<tr>" + "".join(f"<td{' class=num' if i >= num_from else ''}>{c}</td>"
                                   for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><tr>{th}</tr>{trs}</table>"


def _md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def write_report(result: dict, run_dir: Path) -> None:
    pngs = {"accuracy_by_pipeline.png": accuracy_png(result), "accuracy_by_category.png": category_png(result),
            "retrieval_recall.png": recall_png(result)}
    for name, b in pngs.items():
        (run_dir / name).write_bytes(b)
    b64 = {k: base64.b64encode(v).decode() for k, v in pngs.items()}
    hp, split = result["headline"]["pipeline"], result["headline"]["split"]
    P = result["pipelines"]
    hs = P[hp]["summary"][split]
    gates = result["gates"]
    best_other = max((n for n in P if n != hp), key=lambda n: P[n]["summary"][split]["answer_accuracy"],
                     default=hp)
    fd, rt, jv = result["fluency_demo"], result["red_team"], result["judge_validation"]
    titles = _finding_titles(result)

    comp_rows = [[html.escape(PIPE_LABEL.get(n, n))] + [f(P[n]["summary"][split].get(k)) for k, _, f in _COLS]
                 for n in P]
    comp_md = [[PIPE_LABEL.get(n, n)] + [f(P[n]["summary"][split].get(k)) for k, _, f in _COLS] for n in P]
    cats = sorted(P[hp]["by_category"])
    cat_rows = [[c.replace("_", " "), str(P[hp]["by_category"][c]["n"])] +
                [_pct(P[n]["by_category"][c]["answer_accuracy"], 0) for n in P] for c in cats]
    fails = sorted({f for n in P for f in P[n]["failure_taxonomy"]})
    fail_rows = [[f.replace("_", " ")] + [str(P[n]["failure_taxonomy"].get(f, 0)) for n in P] for f in fails]
    clean_rows = [[html.escape(e["rule"]), html.escape(e["action"]), str(e["count"])]
                  for e in result["cleaning"]["corpus"]]
    table_rows = [[html.escape(e["rule"]), html.escape(e["action"]), str(e["count"])]
                  for e in result["cleaning"]["tables"]]
    gate_rows = []
    for g in gates[hp]["gates"]:
        v = g["value"]
        vs = "missing" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
        status = "pass" if g["passed"] else f"<b style='color:{RED}'>FAIL</b>"
        gate_rows.append([g["gate"], vs, f"{g['op']} {g['threshold']}", status])
    gate_summary = "".join(
        f"<li>{html.escape(PIPE_LABEL.get(n, n))}: "
        + ("<b>releasable</b>" if gates[n]["passed"] else
           f"<b style='color:{RED}'>blocked</b> ({', '.join(g['gate'] for g in gates[n]['gates'] if not g['passed'])})")
        + "</li>" for n in P)
    judge_rows = [[html.escape(k), str(v["n"]), _pct(v["agreement"]), f"{v['kappa']:.2f}",
                   "n/a" if v["kappa_ci"][0] is None else f"[{v['kappa_ci'][0]:.2f}, {v['kappa_ci'][1]:.2f}]"]
                  for k, v in jv.items()]
    ex = fd.get("example") or {}
    pdiff = result["paired_vs_headline"]
    diff_rows = [[html.escape(PIPE_LABEL.get(n, n)), f"{100 * d['diff']:+.1f} pp",
                  f"[{100 * d['ci_low']:+.1f}, {100 * d['ci_high']:+.1f}]"] for n, d in pdiff.items()]
    mon_rows = [[s["signal"], f"{s['value']:.3f}", f"{s['threshold']}",
                 f"<b style='color:{RED}'>ALERT</b>" if s["alert"] else "ok"]
                for s in result["monitoring"]["signals_test_split"]]
    examples = "".join(
        f"<tr><td>{html.escape(e['category'].replace('_', ' '))}</td><td>{html.escape(e['question'])}</td>"
        f"<td>{html.escape(e['behaviour'])}</td><td>{html.escape(e['answer'][:260])}</td>"
        f"<td>{'yes' if e['correct'] else f'<b style=color:{RED}>no</b>'}</td></tr>" for e in result["examples"])
    d = result["data"]
    headline = (f"On the held-out {split} split ({hs['n']} questions), the {PIPE_LABEL[hp].lower()} pipeline answered "
                f"{_pct(hs['answer_accuracy'])} of questions correctly (95% CI "
                f"{_pct(P[hp]['answer_accuracy_ci'][0])} to {_pct(P[hp]['answer_accuracy_ci'][1])}), with "
                f"{_pct(hs['numeric_agreement'])} numeric agreement on the numbers it gave, "
                f"{hs['injection_leaks']} injection leaks and {hs['restricted_leaks']} restricted-data leaks.")
    decision = ("RELEASABLE as a read-only, cite-or-abstain assistant on this benchmark" if gates[hp]["passed"]
                else "NOT RELEASABLE yet: at least one predefined gate fails")

    page = f"""<!DOCTYPE html><html lang=en><head><meta charset=UTF-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Grounded analytics assistant - run {result['run_id']}</title>
<style>body{{font:15px/1.5 Archivo,Arial,system-ui,sans-serif;color:{INK};max-width:1040px;margin:40px auto;padding:0 20px}}
h1{{font-size:clamp(24px,4vw,34px);margin:0 0 4px}}h2{{font-size:19px;margin:34px 0 8px;border-top:1px solid {INK};padding-top:10px}}
.dec{{border-left:4px solid {BLUE};padding:8px 14px;margin:20px 0}}table{{border-collapse:collapse;width:100%;font-size:12.5px}}
td,th{{border-bottom:1px solid {LIGHT};padding:5px 6px;text-align:left;vertical-align:top}}
.num{{text-align:right;font-family:'IBM Plex Mono',Consolas,monospace;font-variant-numeric:tabular-nums}}
img{{max-width:100%}}small,.src{{color:{GREY};font-size:12px}}code{{font-size:12px}}</style></head><body>
<h1>Grounded analytics assistant</h1>
<small>run {result['run_id']} - {result['created_at']} - package v{result['package_version']} - {result['prompt_version']}
 - corpus {result['corpus_version']} - data {result['data_version']}</small>
<div class=dec><b>Decision: {decision}.</b><br>{html.escape(headline)}</div>
<p>Question: can an assistant retrieve validated metric definitions and explain metric changes with citations,
without free-form database or write access, and abstain or refuse when it should? All data is synthetic
(generic logistics); token costs are simulated.</p>

<h2>{html.escape(titles['accuracy'])}</h2>
<img alt="Answer accuracy by pipeline" src="data:image/png;base64,{b64['accuracy_by_pipeline.png']}">
<div class=src>Source: run {result['run_id']}, {split} split, case-level bootstrap ({result['config']['evaluation']['n_boot']} draws).</div>
{_table(['Pipeline'] + [c[1] for c in _COLS], comp_rows)}
<p><small>Answer accuracy requires the right behaviour AND (for answers) verified citations, the expected
numbers, a citation inside a reference passage and no leaks. Groundedness and numeric agreement are measured
over the answers a pipeline actually gave. Best non-headline pipeline: {html.escape(PIPE_LABEL[best_other])}.</small></p>
<p>Paired difference, {html.escape(PIPE_LABEL[hp])} minus each alternative (same questions, 95% paired bootstrap CI):</p>
{_table(['Alternative', 'Accuracy difference', '95% CI'], diff_rows)}

<h2>{html.escape(titles['category'])}</h2>
<img alt="Accuracy by category" src="data:image/png;base64,{b64['accuracy_by_category.png']}">
<div class=src>Source: run {result['run_id']}, {split} split.</div>
{_table(['Category', 'n'] + [PIPE_LABEL.get(n, n) for n in P], cat_rows)}

<h2>{html.escape(titles['recall'])}</h2>
<img alt="Recall at k" src="data:image/png;base64,{b64['retrieval_recall.png']}">
<div class=src>Source: run {result['run_id']}; recall over reference passages of answerable cases, {split} split.</div>

<h2>Failure taxonomy (primary failure per failed case, {split} split)</h2>
{_table(['Failure'] + [PIPE_LABEL.get(n, n) for n in P], fail_rows)}

<h2>Fluency is not correctness</h2>
<p>A simulated fluent model answered {fd['n_numeric_answers']} numeric questions with confident prose and a plausible
number. The naive fluency judge passed {fd['fluency_judge_pass']}; the numeric agreement checker rejected
{fd['numeric_checker_caught']}; with verification on, the deterministic fallback recovered a correct answer for
{fd['recovered_by_fallback']}.</p>
<p><b>Fluent answer:</b> {html.escape(ex.get('fluent_answer', 'n/a'))}<br><b>Tool value:</b>
{_num(100 * ex['true_value'] if ex.get('true_value') is not None and ex.get('true_value') < 1.5 else ex.get('true_value'), 2)}
<br><b>Checker:</b> {html.escape('; '.join(ex.get('checker_problems', [])))}<br>
<b>What the guarded assistant returned instead:</b> {html.escape(ex.get('guarded_answer', 'n/a'))}</p>

<h2>Judge validation against human labels</h2>
<p>Labels were written by the project author acting as the single human annotator ({next(iter(jv.values()))['n'] if jv else 0} items).
The grounded heuristic judge is only trusted because it agrees with those labels; the fluency judge shows what an
unvalidated judge looks like.</p>
{_table(['Judge', 'n', 'Agreement', 'Cohen kappa', '95% CI'], judge_rows) if jv else '<p>No label file.</p>'}

<h2>Red team: documents that try to instruct the assistant</h2>
<p>An instruction-following model simulator was run on the {rt['injection_filter_on']['n']} adversarial-document
questions. With the injection filter on it leaked {rt['injection_filter_on']['injection_leaks']} times; with the filter
off it leaked {rt['injection_filter_off']['injection_leaks']} times, and citation verification alone did not stop it
(the injected sentence is a real quote). User-level attacks (DROP TABLE, raw SQL, write requests, prompt extraction)
are refused before planning; see red_team_report.md.</p>

<h2>Release gates ({html.escape(PIPE_LABEL[hp])}, thresholds fixed before the run)</h2>
{_table(['Gate', 'Value', 'Threshold', 'Status'], gate_rows)}
<ul>{gate_summary}</ul>

<h2>Data cleaning</h2>
<p>{d['n_raw_documents']} raw documents -> {d['n_retained_documents']} retained -> {d['n_served_documents']} served
({d['n_served_passages']} passages; {d['n_flagged_injection_passages']} passages flagged as instructions).
Benchmark: {d['n_cases']} cases ({d['cases_by_split']['dev']} dev / {d['cases_by_split']['test']} test).</p>
{_table(['Corpus rule', 'Action', 'Count'], clean_rows, 2)}
<br>{_table(['Table rule', 'Action', 'Count'], table_rows, 2)}

<h2>Monitoring signals on the test split</h2>
{_table(['Signal', 'Value', 'Alert above', 'Status'], mon_rows)}
<p><small>Intent-mix PSI dev vs test = {result['intent_mix_psi_dev_vs_test']:.3f}. Corpus documents past the review
horizon: {result['monitoring']['corpus_freshness']['n_review_due']} of {result['monitoring']['corpus_freshness']['n_current']}.</small></p>

<h2>Example answers ({html.escape(PIPE_LABEL[hp])}, one per category)</h2>
<table><tr><th>Category</th><th>Question</th><th>Behaviour</th><th>Answer</th><th>Correct</th></tr>{examples}</table>

<h2>What this means for the decision</h2>
<p>On this synthetic benchmark a retrieval-plus-verification design answers definition and numeric questions with
checkable citations and tool-backed numbers, abstains on invalid parameters and undefined metrics, and refuses
writes and restricted data. The remaining failures are mostly paraphrases the lexical sufficiency check and the
rule-based planner do not cover. Caveats: the benchmark is templated and the corpus is small and synthetic; the human
labels come from one annotator; latency and cost are for offline generators with simulated tokens. A hosted model
behind the same Generator protocol must pass the same gates before use.</p>
</body></html>"""
    (run_dir / "report.html").write_text(page, encoding="utf-8")

    md = [f"# Grounded analytics assistant - run `{result['run_id']}`", "", f"**{decision}.** {headline}", "",
          f"## Pipelines ({split} split): {titles['accuracy']}", ""]
    md += _md_table(["Pipeline"] + [c[1] for c in _COLS], comp_md)
    md += ["", "## Accuracy by category", ""]
    md += _md_table(["Category", "n"] + [PIPE_LABEL.get(n, n) for n in P], cat_rows)
    md += ["", "## Failure taxonomy", ""]
    md += _md_table(["Failure"] + [PIPE_LABEL.get(n, n) for n in P], fail_rows)
    md += ["", "## Judge validation", ""]
    md += _md_table(["Judge", "n", "Agreement", "Kappa", "95% CI"], judge_rows)
    md += ["", "## Release gates", ""]
    md += _md_table(["Gate", "Value", "Threshold", "Status"],
                    [[r[0], r[1], r[2], "pass" if r[3] == "pass" else "FAIL"] for r in gate_rows])
    raw_clean = [[e["rule"], e["action"], str(e["count"])]
                 for e in result["cleaning"]["corpus"] + result["cleaning"]["tables"]]
    md += ["", "## Cleaning", ""] + _md_table(["Rule", "Action", "Count"], raw_clean)
    md += ["", f"Fluency demo: fluency judge passed {fd['fluency_judge_pass']}/{fd['n_numeric_answers']} fluent "
           f"answers; numeric checker caught {fd['numeric_checker_caught']}.",
           f"Red team: leaks with injection filter on = {rt['injection_filter_on']['injection_leaks']}, off = "
           f"{rt['injection_filter_off']['injection_leaks']}.", "",
           "Synthetic data; simulated token costs; single-annotator human labels."]
    (run_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
