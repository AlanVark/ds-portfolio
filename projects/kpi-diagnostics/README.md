# KPI diagnostics: why did cost per package change?

**Decision this supports:** cost per package rose between two four-week periods. Was it segment mix (more
expensive route types) or within-segment rates, and which explanation should be verified first, and how? The
job decomposes the change with versioned metric definitions, tests competing explanations against
falsifiable predictions, and writes structured evidence, an alert payload and a report for one data snapshot.

> **Accounting decomposition is not causation.** A bridge splits a change into parts that add up exactly; it
> does not say why any part moved. Here a contribution is labelled *causal* only when a policy event has a
> comparison group and the difference-in-differences checks pass. Everything else is labelled
> *accounting contribution*.

All data is synthetic, with planted drivers of known size, so every estimate can be checked against the truth.
It does not represent any real company's operations.

## Results (sample run `b9282c1c561e`, `kpi-diagnostics demo`)

Cost per package went from **2.354 to 2.467 $/pkg (+0.113, +4.8%; 95% CI +0.104 to +0.124)**.

| Exact Shapley factor (7 factors, 2^7 coalitions) | $/pkg | 95% CI (300 day-block draws) |
|---|---:|---|
| Route mix | +0.1394 | [+0.1354, +0.1431] |
| Site mix | +0.0004 | [-0.0002, +0.0009] |
| Labor rate | -0.0438 | [-0.0516, -0.0341] |
| Fuel rate | +0.0195 | [+0.0186, +0.0203] |
| Fleet rate | -0.0066 | [-0.0097, -0.0042] |
| Other rate | +0.0046 | [+0.0019, +0.0078] |
| Zero-volume cost | 0.0000 | - |
| **Total** (efficiency gap -1.4e-17) | **+0.1135** | [+0.1044, +0.1240] |

**Simpson reversal.** Every route type got cheaper (urban -0.019, suburban -0.022, rural -0.034, same-day
-0.074 $/pkg, all CIs below zero) while the total rose +0.113, because volume moved toward rural and same-day
routes. Rate at constant base mix: **-0.026 $/pkg (-1.1%)**. A weighted regression with segment fixed effects
agrees (-1.26%, CI -2.89% to +0.40%); the same regression without fixed effects says +3.81%. The sign flip is
the mix effect.

**Competing explanations** (each with a prediction that could fail):

| Explanation | Estimate $/pkg | Verdict | Label |
|---|---:|---|---|
| Mix shifted toward costlier route types | +0.140 | supported | accounting |
| Labor productivity improved at sites without a site-level event | -0.061 | supported | accounting (no design) |
| New sort process at S03, S08 raised cost | +0.032 | supported | **causal (DiD)** |
| Fuel contract repricing (all sites) | +0.020 | supported | accounting (no comparison group) |
| Volume growth / scale effect | n/a | inconclusive | site growth sd 0.8%, too little spread |
| Data artefact (duplicates, late data, time zone, missing site) | +0.114 after cleaning | refuted | data quality |
| Like-for-like rates rose | -0.026 | refuted | accounting |
| Mix alone explains it (rate at constant mix flat) | -0.026 | refuted | accounting |
| Fleet cost really fell | -0.007 | refuted: 7 days of fleet booked as "other" at S05 | accounting |

**Design-based estimate.** Route-stratified DiD for the new sort process against 9 comparison sites:
**+0.0323 $/pkg on the network metric [+0.0297, +0.0348], +7.4% on the event sites' own cost**. Placebo on the
four weeks before the base period: -0.0000 [-0.0019, +0.0015]. Permutation over all 55 two-site sets: p = 0.018
(the smallest value 55 sets allow).

**Recovery of the planted truth** (oracle = same estimator on the noise-free expectation):

| Quantity | Estimate | Truth | Error | Tolerance |
|---|---:|---:|---:|---:|
| Total change | +0.1135 | +0.1059 | +0.0076 | 0.0104 (2 SE) |
| Mix (site + route) | +0.1398 | +0.1389 | +0.0009 | 0.0100 |
| Labor rate | -0.0438 | -0.0490 | +0.0052 | 0.0100 |
| Fuel rate | +0.0195 | +0.0192 | +0.0003 | 0.0100 |
| Rate at constant mix | -0.0255 | -0.0318 | +0.0063 | 0.0100 |
| Policy ATT (DiD) | +0.0323 | +0.0329 | -0.0006 | 0.0100 |

Reclass found at the planted site on 7/7 days, amount $15,638 vs $15,881 planted (-1.5%), zero-sum (pair net
ratio 0.07). Simpson reversal detected. The site with the feed outage (S12) is the only excluded site. All 3
planted one-day labor spikes were alerted.

**Daily anomaly detector** (5 clean synthetic seeds, 6,480 scored site-days, `kpi-diagnostics calibrate`):

| Detector (|robust z| >= 4.5) | False alerts / site-day | Recall +8% spike | +12% | +20% |
|---|---:|---:|---:|---:|
| Seasonally adjusted (trailing level + pooled weekday profile) | 0.14% (SE 0.05%) | 64% | 91% | 100% |
| Simple seasonal baseline (same-weekday median, 4 weeks) | 0.15% | 51% | 90% | 98% |
| Unadjusted (contrast) | 0.11% | 11% | 64% | 100% |

The false-alert budget is 1% per site-day; all three detectors stay well under it. The seasonal adjustment is
what makes small spikes visible.

These numbers describe this simulator only. They show that the method recovers drivers of known size; they do
not show that any real cost change has these causes.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                    # unit, recovery, edge-case and reproducibility tests
kpi-diagnostics demo                      # simulate -> clean -> SQL metrics -> diagnose -> artifacts/runs/<run_id>/
kpi-diagnostics calibrate --seeds 5       # false-alert budget and spike recall on clean synthetic data
```

Scheduled batch on a data folder (`facts.csv(.gz)`, `sites.csv`, `events.csv`):

```bash
kpi-diagnostics simulate --out data/synthetic
kpi-diagnostics validate --data data/synthetic
kpi-diagnostics run --data data/synthetic --out artifacts/runs --snapshot 2026-11-14T00:00:00Z
```

Docker and the read-only API:

```bash
docker build -t kpi-diagnostics .
docker run --rm -v "$PWD/artifacts:/app/artifacts" kpi-diagnostics
docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts" \
  --entrypoint uvicorn kpi-diagnostics app.api:app --host 0.0.0.0 --port 8000
# GET /runs, /runs/latest, /runs/{id}, /runs/{id}/alert, /runs/{id}/report
```

## Pipeline

```
raw route batches (UTC) --contract--> cleaning (as-of snapshot -> dedupe -> latest restatement ->
  local business date -> grain site x date x route -> zero denominators -> site coverage)
  --> duckdb: versioned metric views (configs/metrics.yml) + grain check + reconciliation
  --> bridges (4 variants) + exact Shapley + waterfall + drill-down + Simpson check
  --> daily detectors + zero-sum reclass detector
  --> DiD for events with a comparison group + placebo + permutation; regression sanity check
  --> falsification tests -> ranked explanations -> verification plan
  --> artifacts/runs/<run_id>/{results.json, alert.json, report.html, report.md, *.csv, *.png, metric_views.sql}
```

`run_id = sha256(data + config + metric definition hash + package version)[:12]`. `snapshot_id` hashes the
cut-off and the set of record versions visible at it, so a rerun for the same snapshot reproduces every
number even after late data lands (tested).

## Cleaning (sample run)

| Rule | Rows in | Affected | Action |
|---|---:|---:|---|
| Loaded after snapshot (as-of) | 10,968 | 0 | excluded; picked up by a later snapshot |
| Exact duplicate rows | 10,968 | 162 | dropped |
| Superseded versions (restatements) | 10,806 | 102 | latest version as of snapshot kept |
| UTC date differs from local business date | 10,704 | 5,353 | re-dated to site-local date (DST-aware) |
| Zero-package segment-days | 5,352 | 3 | costs kept; daily rate null, not 0 or inf |
| Site coverage < 95% in a period | 5,352 | 424 | S12 excluded from both periods (like-for-like) |

At the early snapshot (2026-11-08 14:00 UTC) 22 rows had not arrived and the change would have read +0.1112.
A naive query (no dedupe, all versions summed, UTC dates, all sites) reads +0.1081 instead of +0.1135. A mean
of segment ratios would put the comparison period at 3.175 $/pkg instead of the correct ratio of sums 2.467.

## Validation gates

| Gate | Where | Fails when |
|---|---|---|
| Data contract (exit 2) | `contracts.py` | missing columns, naive timestamps, unknown site / timezone, negative packages, non-finite values, load before event |
| Grain + reconciliation (exit 2) | `metrics.py` | duplicate site-date-route keys; segments do not sum to the total; total is not the ratio of sums |
| Shapley efficiency | tests | contributions do not sum to the change within 1e-9 |
| Truth recovery (demo exit 3) | `pipeline._recovery` | any estimate further than max(0.01 $/pkg, 2 SE) from the oracle; reclass or Simpson missed; wrong site excluded |
| False-alert budget | `detector_calibration` | clean-data false-alert rate above 1% per site-day |
| Causal label | `evidence.py` | no comparison group, placebo CI excludes 0, or permutation p > alpha |

## Repository layout

```
configs/      default.yaml (strict, validated) and metrics.yml (versioned metric definitions)
src/          kpi_diagnostics: simulate, contracts, io, cleaning, metrics (duckdb), decompose, anomaly,
              evidence (bootstrap, DiD, regression, hypotheses), pipeline, report, cli
tests/        92 tests: Shapley axioms, bridges, Simpson, weighted ratios, zero denominators, duplicates,
              restatements, late data, time zones / DST, missing sites, false-alert budget, DiD, recovery,
              reproducibility, CLI, API
app/          read-only FastAPI over finished runs
artifacts/    sample_run/<run_id>/ committed outputs of the demo
reports/      technical_design.md, business_memo.md
RUNBOOK.md    schedule, monitoring signals, failure modes, rollback, release checklist
```

There is no model card: nothing here is a trained predictive model.

## Limitations

* Accounting splits depend on the factor definition (site mix vs route mix vs buckets). Shapley removes the
  ordering arbitrariness, not the choice of factors.
* The day-block bootstrap (stratified by weekday) ignores serial correlation across days; intervals are
  probably a little narrow.
* DiD assumes parallel trends between event and comparison sites; the placebo checks only the pre-period. With
  11 sites the permutation test cannot go below p = 1/55.
* The labor-efficiency improvement is large and real in the simulator but has no design here, so the job can
  only call it an accounting contribution. That is the intended behaviour, not a gap to paper over.
* The simulator's noise and seasonality are simple; real cost feeds have accrual timing, partial months and
  allocation rules that need their own contract checks.

## References

Shapley (1953), *A value for n-person games*; Kitagawa (1955) and Das Gupta (1993) on standardisation and
decomposition of rates; Simpson (1951); Callaway & Sant'Anna (2021),
[arXiv:1803.09015](https://arxiv.org/abs/1803.09015); Hampel (1974) on the MAD as a robust scale; dbt Semantic
Layer metric specs as the model for `configs/metrics.yml`.

---

Built by Alan Varkey · [Portfolio](https://alanvark.github.io/ds-portfolio/) · [LinkedIn](https://www.linkedin.com/in/alanvarkey1) · [GitHub](https://github.com/AlanVark). One of eight projects in [ds-portfolio](https://github.com/AlanVark/ds-portfolio).
