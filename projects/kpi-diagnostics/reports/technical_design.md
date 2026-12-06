# Technical design: KPI diagnostics for cost per package

## 1. Problem framing
The metric is a weighted ratio, `R = sum(cost) / sum(packages)`, over segments s = site x route type and cost
buckets b (labor, fuel, fleet, other). Between a base period and a comparison period R changes for three kinds
of reason: the weights moved (mix), the segment rates moved (rate), or the data is wrong (duplicates, late
loads, time zones, missing sites, reclasses). The question a reviewer asks is "is this mix or rate, where, and
what do we check first?". The job answers it for one data snapshot and refuses to call any part causal unless
there is a design.

Estimand for every accounting split: the decomposition of the observed `R1 - R0` computed from the cleaned,
like-for-like data. Estimand for the one causal claim: the average effect on the treated (ATT) of a policy
event, expressed in $/pkg of the network metric.

## 2. Assumptions
* Business date = local calendar date of the batch close at the site (IANA zone, DST-aware). A batch closing at
  23:40 local belongs to that day even though it is the next day in UTC.
* Periods are whole weeks so weekday seasonality cancels in the comparison.
* Like-for-like: a site below 95% site-day coverage in either period is excluded from both. Including it would
  create a spurious mix effect.
* Snapshot semantics: a record version is visible if `loaded_at <= snapshot_ts`; the latest visible version per
  `record_id` wins; exact duplicates are dropped.
* Cost on a segment with zero packages stays in the total as an explicit `zero_volume` term, never dropped and
  never divided by zero.
* A segment present in only one period borrows the other period's rate, so its contribution is pure mix (it
  entered or left) and its rate effect is exactly zero.
* DiD: parallel trends between event sites and comparison sites in each route type; no anticipation; no
  spillover between sites.

## 3. Method choices
**SQL layer (duckdb).** `configs/metrics.yml` holds dbt-style metric definitions (name, version, numerator,
denominator, components, grain, filters, status). Expressions are validated against a column whitelist before
they reach SQL. Each version compiles to four views (base, segment x period, total x period, site x day). The
job fails on duplicate grain keys, segments that do not sum to the total, or a total that is not the ratio of
sums. `results.json` records the metric version and a hash of its logic.

**Bridges.** Four standard two-factor variants (base-weighted rate, comparison-weighted rate, three-term with
interaction, midpoint). They all add up; they differ in where the interaction term goes (-0.0016 $/pkg in the
sample run). The midpoint variant equals the two-factor Shapley value and is the one used.

**Shapley over 7 factors.** Site mix, route mix within site, four bucket rates and zero-volume cost; the metric is
evaluated for all 2^7 coalitions and the exact Shapley value computed. Efficiency (sum = total change) holds to
float precision and is tested, as are symmetry, the dummy axiom and equality with the average over all
orderings.

**Drill-down.** Segment mix is measured against the average rate (`dw_s * (r_bar_s - R_bar)`), so moving volume
into a segment costlier than average is positive and the rows still sum to the total.

**Simpson check.** Aggregate to a grain (route type by default); a reversal is flagged when every group's rate
moves opposite to the total. The explanation reports the within-group rate effect and the mix effect.

**Uncertainty.** Day-block bootstrap within each period and weekday (all segments of a day move together), 300
draws, percentile intervals.

**Anomalies.** Log cost per package per site-day. Primary detector: residual from a trailing 7-day level plus a
weekday profile pooled across sites over 4 weeks, scored with a robust z (median / 1.4826 MAD over the trailing
28 residuals). Second detector: simple seasonal baseline (median of the same weekday over 4 weeks). Third:
unadjusted, as a contrast. Everything looks strictly backwards (tested). The false-alert rate is measured on
clean synthetic data on every run and against a 1% per site-day budget.

**Reclass detection.** Per site-day and bucket, expected cost = seasonal baseline of the bucket rate x packages.
A day is flagged when the lowest bucket z <= -4, the highest >= +4, and that pair offsets
(`|dev_from + dev_to| / (|dev_from| + |dev_to|) <= 0.25`).

**Designs for events.** An event gets a DiD only if it has at least 3 untreated sites and starts at the
comparison period start. The DiD is route-stratified: counterfactual rate of a treated segment = its base rate
x the comparison/base ratio of control segments of the same route type. Checks: placebo on the 4 weeks before
the base period (CI must cover 0) and a Fisher permutation over all same-size site sets (p <= alpha). Only then
is the label "causal estimate". A network-wide event has no comparison group and stays "accounting".

**Regression sanity check.** WLS of log cost per package on a comparison dummy with weekday dummies, with and
without site x route fixed effects, site-clustered SEs (CR1). The fixed-effects coefficient must agree in sign
with the rate at constant mix and be within 1 pp of it.

**Falsification tests.** Each hypothesis has a prediction that could fail and a verdict rule: supported when the
CI excludes zero in the predicted direction and the estimate clears materiality (0.01 $/pkg); refuted when the
CI rules out a material effect in that direction; otherwise inconclusive. "Mix alone" is tested as an
equivalence (rate at constant mix within +/-0.01). "Fleet cost fell" is refuted by a zero-sum reclass on the
same site-days. "Data artefact" compares a naive query with the cleaned result.

## 4. Validation against planted truth
The generator has two layers: a noise-free expectation with any subset of drivers switched on, and noisy
batches with defects drawn from it. Truth is (a) the exact Shapley value of each planted driver over the six
drivers (64 expectation runs) and (b) an oracle: the same estimators applied to the noise-free expectation.
Recovery gates compare estimates to the oracle with tolerance max(0.01 $/pkg, 2 bootstrap SE). In the sample
run every gate passes: total change error +0.0076 (tolerance 0.0104), mix +0.0009, DiD -0.0006, reclass 7/7
days and -1.5% on amount, Simpson reversal detected, outage site excluded, 3/3 spikes alerted.

## 5. Alternatives rejected
* **Sequential (ordered) decomposition.** Results depend on the order of factors; Shapley averages over orders.
* **Log-mean Divisia index (LMDI).** Also exact and order-free, but harder to explain to a finance reviewer and
  awkward with zero-volume segments. Shapley handles zeros through the explicit z term.
* **Mean of segment ratios.** Wrong estimand (3.175 vs 2.467 $/pkg in the comparison period).
* **Plain z-score on raw daily rates.** Weekday seasonality inflates the scale: 11% recall on +8% spikes vs 64%
  after adjustment, at a similar false-alert rate.
* **TWFE regression as the causal estimate.** Fine here with one start date, but the route-stratified ratio
  DiD reports the effect directly in metric units and avoids mix contamination.
* **Calling the big labor improvement "causal".** No event and no comparison group; it stays an accounting
  contribution and goes into the verification plan as an open question.

## 6. Production
`kpi-diagnostics run` is a batch CLI with typed config, a data contract, structured logging, an immutable run
folder keyed by `run_id` and a `LATEST` pointer. Outputs: `results.json` (contributions with CIs, affected
segments, data-quality flags, metric definition version and hash, snapshot id), `alert.json` (severity, top
contributors and segments, recent anomalies, causal claims, data-quality summary), `report.html` (waterfall,
Simpson view, drill-down, evidence table, DiD, reclass, anomalies, cleaning log, truth recovery),
`drilldown.csv`, `site_day_scores.csv`, `cleaning_log.csv` and the compiled SQL. `app/api.py` serves finished
runs read-only.
