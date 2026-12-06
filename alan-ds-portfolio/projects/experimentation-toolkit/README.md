# Experimentation toolkit: design credible experiments, pick the right test

**Decision this supports:** before launch, *how big, how long, which test, which stopping rule*; after launch,
*what changed, with what uncertainty, and is the data healthy enough to believe it*. The toolkit plans an
experiment from a typed config, refuses analyses that would give miscalibrated p-values, analyses finished
experiments into immutable, versioned reports (null results included), and proves by simulation that every test
holds its nominal error rate.

> Data is public (Hillstrom 2008 e-mail experiment) or synthetic with known truth. Nothing here represents any
> employer's data, systems or outcomes.

## What is inside

| Layer | Modules | What it shows |
|---|---|---|
| Statistical methods reference | `distributions`, `stattests` | Normal, t, chi-square, F via incomplete beta/gamma written in numpy/math; Welch, Student, paired t, two-proportion z (pooled/unpooled), Fisher exact, chi-square, McNemar (exact + CC), Mann-Whitney U (tie-corrected, rank-biserial), permutation, bootstrap, Yuen trimmed, OLS with HC1 and CR1, cluster-means Welch, Poisson exact / quasi-Poisson, delta method for ratio metrics. Each returns a typed `StatResult` with estimate, CI, p-value, assumptions checked and warnings. |
| Design | `design`, `sequential`, `planning` | Analytic and simulated power, sample size, MDE, cluster design effect and ICC, CUPED, SRM check, Bonferroni / Holm / BH, O'Brien-Fleming alpha-spending boundaries by exact recursion, preregistration document. |
| Guard rails | `config`, `selector` | Strict pydantic experiment config; the selector recommends the test and **refuses** invalid plans (cluster-randomized but analysed per unit, paired test on unpaired data, continuous peeking, wrong metric type) or warns and switches (tiny cells -> Fisher, unbalanced Student -> Welch). |
| Evidence | `simulate`, `validation` | Monte Carlo Type I error with MC SE for every test (plus deliberately naive analyses that should fail), power vs analytic, CUPED variance reduction vs rho^2, peeking inflation and the alpha-spending fix, SRM false-alarm/detection, MNAR bias, multiple endpoints. |
| Production | `data`, `analysis`, `report`, `pipeline`, `cli`, `app/api.py` | Logged cleaning, data contract (exit 2), selector refusal (exit 3), `run_id` = sha256(data + config + version), immutable run folders + LATEST, self-contained HTML report, read-only API. |

Formulas for every method: [`reports/statistical_methods_reference.md`](reports/statistical_methods_reference.md).
Design choices and rejected alternatives: [`reports/technical_design.md`](reports/technical_design.md).
How to read CIs and business impact: [`reports/business_memo.md`](reports/business_memo.md).

## Results

All numbers below are copied from committed artifacts produced by the commands at the end of this section:
real-data readout [`artifacts/sample_run/68e77b91155f/`](artifacts/sample_run/68e77b91155f/report.html) (`results.json`) and
validation suite [`artifacts/validation/fcf80a23927d/`](artifacts/validation/fcf80a23927d/validation_report.html)
(`validation.json`, seeds stored inside). Test suite: **87 passed, 0 failed, 5 skipped** in the
sandbox harness (19 s; skips are the scipy/statsmodels cross-checks, which run in CI, plus the
FastAPI tests in `test_api.py`, which are not collected there).

### Real data: Hillstrom e-mail experiment (64,000 customers, two-week outcomes)

Data health: 21,306 / 21,307 / 21,387 customers in No / Mens / Womens e-mail, SRM chi-square =
0.220, p = 0.90 (no mismatch). Cleaning dropped 0 rows; 6,562 identical rows were kept and counted
(no customer key). The control arm matches the planning baselines in the config (visit
10.62% vs 10.6% planned, conversion 0.573% vs 0.57%, spend mean $0.653 vs $0.65).

| Arm vs No E-Mail | Metric | Test (selector) | Control | Treatment | Effect | 95% CI | Rel. lift | p (Holm, 6 tests) |
|---|---|---|---|---|---|---|---|---|
| Mens E-Mail | visit | two_proportion_z | 10.62% | 18.28% | +7.66 pp | [+7.00 pp, +8.32 pp] | +72% | 3.4e-111 |
| Womens E-Mail | visit | two_proportion_z | 10.62% | 15.14% | +4.52 pp | [+3.89 pp, +5.16 pp] | +43% | 1.6e-43 |
| Mens E-Mail | conversion | two_proportion_z | 0.57% | 1.25% | +0.68 pp | [+0.50 pp, +0.86 pp] | +119% | 6.1e-13 |
| Womens E-Mail | conversion | two_proportion_z | 0.57% | 0.88% | +0.31 pp | [+0.15 pp, +0.47 pp] | +54% | 3.1e-04 |
| Mens E-Mail | spend | welch_t | $0.653 | $1.423 | $+0.770 | [$+0.485, $+1.055] | +118% | 3.5e-07 |
| Womens E-Mail | spend | welch_t | $0.653 | $1.077 | $+0.424 | [$+0.169, $+0.680] | +65% | 0.0011 |

* **All 6 confirmatory comparisons are significant after Holm.** The Mens e-mail beats the Womens e-mail on all
  three metrics in point estimate (visit +3.14 pp more). The Mens-vs-Womens difference itself was not a
  preregistered comparison.
* **CUPED barely helps here:** with `history` (pre-period spend) as covariate the variance reduction is
  0.04% to 0.44% across the 6 pairs, because history is almost uncorrelated with two-week outcomes. Estimates moved by
  at most 0.05 unadjusted SEs. Reported as measured; no improvement is claimed.
* **Spend is zero-inflated and heavy-tailed:** 0.90% of customers spend anything, and the top 0.1% of customers
  account for 34.9% of all spend. Spend is also top-coded at $499 in the file (12 buyers), so a cap at p99 of
  positive spend would not bind. The capped check therefore uses p95 ($362). The robustness methods agree:

| Arm | Method | Effect on spend per customer | 95% CI |
|---|---|---|---|
| Mens E-Mail | Welch t, raw mean | $+0.770 | [$+0.485, $+1.055] |
| Mens E-Mail | Bootstrap mean (B=2000) | $+0.770 | [$+0.493, $+1.057] |
| Mens E-Mail | Welch t, capped at pooled p95 of positive values ($362) | $+0.737 | [$+0.474, $+1.000] |
| Mens E-Mail | Yuen 10% trimmed mean | degenerate (no p-value) | n/a |
| Womens E-Mail | Welch t, raw mean | $+0.424 | [$+0.169, $+0.680] |
| Womens E-Mail | Bootstrap mean (B=2000) | $+0.424 | [$+0.165, $+0.685] |
| Womens E-Mail | Welch t, capped at pooled p95 of positive values ($362) | $+0.413 | [$+0.176, $+0.651] |
| Womens E-Mail | Yuen 10% trimmed mean | degenerate (no p-value) | n/a |

* **Segments (exploratory, by pre-period purchase history):** the visit lift is not uniform (interaction Wald p =
  9.0e-06 for Mens, 7.3e-22 for Womens). The Womens e-mail lifts visits by
  +7.40 pp among womens-only buyers but only +1.11 pp among mens-only buyers;
  the Mens e-mail lifts visits +6.92 pp / +7.06 pp / +13.44 pp in mens-only / womens-only / both.
  These are hypotheses for a targeted follow-up test, not confirmed findings.
* **Per 1,000 customers e-mailed** (observed in this 2008 campaign; illustrative, not a forecast): Mens e-mail
  +76.6 visits [70.0, 83.2], +6.8 orders [5.0, 8.6], +$770 spend
  [$485, $1055]; Womens e-mail +45.2 visits, +3.1 orders, +$424 spend [$169, $680].
  Gross of sending cost.
* **Guardrail not assessable:** the plan's `unsubscribe` guardrail is not in the public file, and the run says so
  in its warnings. A real ship decision would need it.
* **What it means:** the Mens e-mail is the better default, with the visit effect estimated tightly enough to plan on
  (+7.00 pp lower bound). The revenue effect is real but less precise, and about a third of spend comes from the top 0.1% of customers, so
  revenue should be planned from the lower CI bound, not the point estimate.

### Validation suite (synthetic data with known truth, seed 20261205)

| Check | Measured | Expected |
|---|---|---|
| Type I error, 16 valid tests (2,000 null reps each; permutation 300) | 16/16 hold alpha; rates 0.45% to 5.65% (MC SE ~0.5 pp) | <= 5% + 3 MC SE |
| Fisher exact, n = 40/arm, p = 0.05 | 0.45% | conservative (discrete) |
| Student t, unequal n and SD (smaller arm noisier) | **10.60%** | over-rejects; Welch on same data 4.80% |
| Poisson SE on overdispersed counts | **27.30%** | over-rejects; quasi-Poisson 5.40% |
| Per-event z on a ratio metric (views treated as independent) | **8.00%** | over-rejects; delta method 4.95% |
| Per-unit Welch on cluster-randomized data (40 x 25, ICC 0.05) | **19.25%** | over-rejects; CR1 5.10%, cluster means 5.00% |
| Power, simulated vs analytic (8 designs, 1,000 reps) | max gap 2.0 MC SE (e.g. n = 200/arm, d = 0.25: 68.7% vs 70.5%) | within ~2 MC SE |
| CUPED, rho = 0.7 | variance reduction 52.1% (theory rho^2 = 49%); power 66.2% -> 94.2% | ~49% |
| Peeking at 5 / 10 / 20 looks, 1.96 each time | **15.2% / 19.7% / 25.0%** false positives | inflated |
| Same paths, O'Brien-Fleming alpha spending | 5.50% / 4.69% / 5.19% (MC SE ~0.22 pp; 10,000 reps) | ~5% |
| SRM check (p < 0.001) | false alarms 0.25% (n = 20,000); detects a 1% logging loss 96.6% of the time at n = 1,000,000 | ~0.1% / high |
| 10 endpoints, all null (rho 0.3) | FWER 34.1% unadjusted -> Holm 4.0%, BH 4.1% | < 40% (40% if independent) / <= 5% |
| BH with 5 true effects | FDR 2.9%, average power 75.2% (Holm 62.0%) | FDR <= 5% |
| MNAR missingness in treatment (20%) | bias -0.299 on a true effect of 0.25, CI coverage 24.4% (MCAR: bias +0.008, coverage 94.8%) | why missingness is gated |

O'Brien-Fleming bounds (two-sided alpha 0.05, 5 equal looks): 4.877, 3.357, 2.680, 2.290, 2.031, matching the published
Lan-DeMets values. Notes: the 1-look and 5-look fixed-horizon rates (5.40%, 5.33%) sit 1.5-1.8 MC SE above 5%. Peeking
uses a z statistic with estimated variance at 50 per arm per look, which is slightly anti-conservative. The fixed-horizon test on the same paths shows the same excess, so the OBF
rates of 5.61% (2 looks) and 5.50% (5 looks) reflect that small-sample effect rather than the boundaries.

Commands that produce them (in this sandbox the Hillstrom path was `datasets/hillstrom/...csv`):

```bash
python scripts/download_data.py                                   # Hillstrom CSV -> data/raw/ (sha256 checked)
exptoolkit analyze --data data/raw/hillstrom.csv --out artifacts/sample_run
exptoolkit simulate --out artifacts/validation                    # validation suite, seeds in the config
exptoolkit plan --out reports/preregistration.md
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                                  # unit, edge-case, refusal, Monte Carlo and CLI tests
exptoolkit plan                                         # preregistration for configs/default.yaml
exptoolkit --config configs/examples/refuse_cluster_naive.yaml select   # exit code 3: design refused
exptoolkit --config configs/examples/store_rollout.yaml plan --out reports/store_plan.md   # CR1 + OBF looks
exptoolkit demo                                         # synthetic Hillstrom-schema experiment, known lifts
exptoolkit analyze --data data/raw/hillstrom.csv        # real data -> artifacts/runs/<run_id>/
exptoolkit simulate                                     # validation suite -> artifacts/validation/<id>/
```

Docker:

```bash
docker build -t exptoolkit .
docker run --rm -v "$PWD/artifacts:/app/artifacts" exptoolkit                       # demo run
docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts" \
  --entrypoint uvicorn exptoolkit app.api:app --host 0.0.0.0 --port 8000             # read-only API
```

## Pipeline

```
configs/*.yaml --pydantic--> ExperimentConfig --selector--> test per metric | REFUSE (exit 3)
      |                                  \--planning--> preregistration.md (n, MDE, runtime, bounds)
      v
raw CSV --clean (logged rules)--> contract (exit 2) --> SRM --> selected test per arm x metric
        --> Holm (confirmatory) + BH --> CUPED (pre-period history) + OLS-HC1 check
        --> heavy-tail robustness (bootstrap, capped mean, trimmed mean) --> segments + interaction tests
        --> artifacts/runs/<run_id>/{results.json, report.html, report.md, effects.csv, cuped.csv,
                                      segments.csv, cleaning_log.csv, effects.png, segments.png}
```

## Real-data example: Hillstrom e-mail experiment

64,000 customers randomized to a Mens e-mail, a Womens e-mail or no e-mail; outcomes over two weeks: `visit`,
`conversion`, `spend`. The readout covers:

* **SRM** chi-square on arm counts against the 1/3-1/3-1/3 plan.
* **Effects per arm vs control** with 95% CIs for visit and conversion (two-proportion z, chosen by the selector)
  and spend (Welch), relative lifts with delta-method CIs.
* **Holm** across the 2 arms x 3 metrics confirmatory family; BH q-values shown alongside.
* **CUPED** with `history` (last-12-month spend measured *before* the campaign, so a valid pre-treatment
  covariate), theta estimated arm-blind on the pooled sample, OLS-HC1 with the centred covariate as a cross-check.
* **Heavy-tailed spend**: Welch on the mean, percentile bootstrap, mean capped at the pooled 95th percentile of
  positive spend (the data is top-coded at $499 = p99, so a p99 cap would not bind; the code warns when a cap does not bind), and a Yuen trimmed-mean test that is reported as *degenerate* because ~99% of spend values are
  zero (a trimmed mean of a zero-inflated outcome is zero in every arm).
* **Segment heterogeneity** by pre-period purchase history (mens only / womens only / both), with joint Wald
  interaction tests; labelled exploratory, BH within the family.

## Data cleaning (visible, counted)

| Rule | Action |
|---|---|
| arm label whitespace | fixed |
| arm missing or not in config | dropped |
| missing or non-numeric outcome | dropped (per-arm missing rates checked by the contract) |
| binary outcome not in {0, 1}; negative spend | dropped |
| conversion without visit; spend > 0 without conversion | dropped (funnel inconsistency) |
| conversion with zero spend | flagged, kept |
| pre-period covariate missing or negative | dropped |
| identical rows | kept and counted (no customer key, so identical rows are plausibly distinct customers) |
| purchase-history segment | derived from `mens` / `womens` (pre-treatment) |

The cleaning log with row counts is in every report and `cleaning_log.csv`.

## Validation gates

| Gate | Fails when |
|---|---|
| Data contract | missing columns, fewer than `min_rows`, an arm with < 2 rows, a constant metric (exit 2) |
| Selector | invalid design for the planned analysis (exit 3); warnings recorded in the report |
| SRM | p < 0.001: the report says effects are not trustworthy |
| Covariate balance | CUPED covariate differs between arms at p < 0.001 |
| Differential missingness | > 2 pp gap between arms |
| Release | any valid test in the validation suite rejecting more than alpha + 3 MC SE |

## Repository layout

```
configs/        default.yaml (Hillstrom as a preregistered test), examples/ (store rollout; two refused designs)
src/exptoolkit/ distributions, stattests, results, design, sequential, selector, config, simulate, data,
                analysis, planning, validation, report, pipeline, cli
tests/          distributions vs table values, every test vs hand values/identities, design, sequential
                bounds, selector refusals, cleaning rules, pipeline, Monte Carlo, CLI, API, scipy/statsmodels
                cross-checks (CI only)
app/            read-only FastAPI over finished runs
reports/        statistical_methods_reference.md, technical_design.md, business_memo.md
scripts/        download_data.py (official URL + sha256)
RUNBOOK.md      schedule, monitoring thresholds, failure modes, rollback, release checklist
```

## Limitations

* CR1 with t(G-1) can over-reject with very few clusters; a wild cluster bootstrap is not implemented.
* No Wilcoxon signed-rank test; paired ordinal outcomes fall back to a paired t with a warning.
* Group-sequential support covers efficacy bounds only (no futility).
* The Hillstrom data is one 2008 campaign with a two-week window and no guardrail metrics (e.g. unsubscribes),
  so the business translation is illustrative, not a forecast.
* Segment results are exploratory and not part of the confirmatory family.

## References

Welch (1947); Agresti & Caffo (2000), *Simple and effective confidence intervals for proportions and
differences of proportions*; Hanley & McNeil (1982); Yuen (1974); Cameron & Miller (2015), *A Practitioner's
Guide to Cluster-Robust Inference*; Deng, Xu, Kohavi & Walker (2013), *CUPED*; Deng, Lu & Litz (2017), delta
method in online experiments; Lan & DeMets (1983), *Discrete sequential boundaries for clinical trials*;
Holm (1979); Benjamini & Hochberg (1995); Kohavi, Tang & Xu (2020), *Trustworthy Online Controlled Experiments*;
Hillstrom (2008), MineThatData E-Mail Analytics and Data Mining Challenge.

---

Built by Alan Varkey · [Portfolio](https://alanvark.github.io/ds-portfolio/) · [LinkedIn](https://www.linkedin.com/in/alanvarkey1) · [GitHub](https://github.com/AlanVark). One of eight projects in [ds-portfolio](https://github.com/AlanVark/ds-portfolio).
