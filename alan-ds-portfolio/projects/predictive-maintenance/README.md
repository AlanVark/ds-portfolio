# 04 · Predictive maintenance: who to inspect first, and how long engines have left

**Decision.** A maintenance team can inspect only a fixed share of its equipment each period (the alert
budget). Which devices go to the front of the inspection queue, and how much remaining useful life (RUL)
does each engine have, so that work can be planned before it fails?

**Answer from the committed run (`d942e82f96f6`).** Rank devices by the calibrated gradient-boosted risk
score: with a budget of 40 inspections per 2,000 processes, 62% of inspection slots go to real failures,
versus 32% for a two-rule baseline (paired bootstrap difference +0.30, 95% CI [+0.12, +0.48]). For
engines, the RUL model has a test RMSE of 16.3 cycles against 36.8 for the mean-life baseline. On 20
held-out engines, every failure was flagged at least 10 cycles ahead, with no early false alarms.

> All data are synthetic or simulated: **AI4I 2020 is a synthetic dataset** (generated from published
> rules) and **C-MAPSS is a simulation** of turbofan engines. The telemetry stream is simulated too.
> Nothing here is a validated safety or engineering claim, and costs are illustrative units.

## Data

| Dataset | Real/synthetic | Size | Use |
|---|---|---|---|
| UCI AI4I 2020 Predictive Maintenance (CC BY 4.0) | public file; **synthetic in origin** | 10,000 processes, 339 failures | failure-risk classifier, alert budget, cost threshold |
| NASA C-MAPSS FD001 (public domain) | public file; **simulated engines** | 100 run-to-failure + 100 truncated test engines | RUL regression, event-level alerting, survival |
| Telemetry stream | seeded simulator (AI4I failure rules) | 150 devices x 240 steps, 36,378 events | production path in shadow mode |

Hashes, URLs and licences: [`data/README.md`](data/README.md). Raw files are not committed;
`scripts/download_data.py` fetches them and checks their sha256.

## Methods

* **Cleaning** (each rule is counted in the log, even when the count is zero): duplicates, out-of-order
  ids/cycles, missing readings (forward-filled from the past only, never back-filled), per-sensor range
  checks, Celsius readings converted to Kelvin (and Kelvin to Celsius exactly, K − 273.15),
  near-zero-variance sensors dropped using train data only, and AI4I label quirks.
* **AI4I classifier.** The data are split in time order by UDI: train 1–6000, calibration 6001–8000,
  test 8001–10000. A stratified random split is reported only as a sensitivity check. Models: a rule
  baseline (tool wear > 200 min, or power outside 3.5–9 kW), L2 logistic regression fit by IRLS, and
  histogram gradient boosting with logistic loss, all written in numpy. Calibration uses Platt and
  isotonic (PAV) fits, checked with a reliability diagram, Brier and ECE. Also reported: PR-AUC,
  precision@k for the alert budget, a cost-optimal threshold set from config, and metrics by product
  type.
* **Leakage guard.** TWF/HDF/PWF/OSF/RNF make up the label. They are blocked by the config validator
  and by a contract check, and a test confirms that flipping them leaves every feature unchanged.
* **C-MAPSS RUL.** The validation split is grouped by engine (a test confirms no engine appears on both
  sides). Features come from trailing windows (5 and 20 cycles) and use only cycles ≤ t (also tested).
  The target is piecewise-linear RUL capped at 125. Models: mean-life baseline, ridge and histogram GBM.
  Scoring uses the official test set against `RUL_FD001`: RMSE and the asymmetric PHM08 score. At event
  level: recall of failures with lead ≥ 10 cycles, and false alarms per engine-cycle.
* **Survival.** Kaplan–Meier with Greenwood intervals. All 100 training failures are observed, so a
  censored copy is made with independent random observation cut-offs; 38 engines end up censored. Also
  fitted: a censored Weibull MLE (Newton on the profile likelihood) and Cox proportional hazards
  (Newton–Raphson on the Breslow partial likelihood) with early-life sensor covariates.
* **Production (shadow mode).** The pipeline runs: ingestion with range, unit and timestamp checks;
  episodes from the maintenance log; windowed aggregation; scoring from a file-based model registry,
  with deterministic `inference_id`s; alert dedup by device and episode; a mock inspection queue that
  respects the budget; delayed-label reconciliation; and monitoring (calibration drift, PSI,
  false-alarm rate). A canary release with a feature-order bug is caught, and the run rolls back
  automatically.

```
data/raw ─▶ contracts ─▶ cleaning log ─▶ features ─┬─▶ AI4I: rule | logistic | GBM ─▶ calibrate ─▶ budget / cost threshold
                                                   ├─▶ C-MAPSS: baseline | ridge | GBM ─▶ test RMSE, PHM08, lead time
                                                   └─▶ survival: KM | Weibull | Cox
registry (rule-v1, gbm-v2) ─▶ telemetry ingest ─▶ windows ─▶ score + inference_id ─▶ dedup ─▶ queue (budget)
        ▲                                                       └─▶ delayed labels ─▶ monitoring ─▶ rollback
        └──────────────────────────── rollback (ACTIVE pointer, append-only history) ◀──────────────┘
```

## Results (run `d942e82f96f6`; every number is from `artifacts/sample_run/d942e82f96f6/results.json`)

**Failure-risk ranking, AI4I test block (UDI 8001–10000; 2,000 processes, 39 failures; 500 bootstrap draws)**

| Model | PR-AUC [95% CI] | ROC-AUC | precision@40 [95% CI] | recall@40 | Brier (isotonic) |
|---|---|---|---|---|---|
| Rule baseline (wear, power band) | 0.291 [0.194, 0.429] | 0.965 | 0.325 [0.175, 0.475] | 0.333 | 0.0169 |
| Logistic, L2 (IRLS) | 0.386 [0.241, 0.538] | 0.884 | 0.375 [0.250, 0.550] | 0.385 | 0.0160 |
| **Histogram GBM** | **0.646 [0.488, 0.801]** | 0.957 | **0.625 [0.450, 0.800]** | 0.641 | 0.0108 |

* A stratified *random* split gives a GBM PR-AUC of 0.825. The honest time-ordered split gives 0.646,
  because the failure rate falls over time (4.25% → 2.25% → 1.95%).
* Calibration did not help on the test block: GBM Brier went from 0.0103 to 0.0108 with isotonic, and
  ECE from 0.0041 to 0.0073. The isotonic calibrator stays in the serving path as a guard, and live
  calibration is monitored.
* Costs at the illustrative 5,000 : 250 ratio, on the test block:

| Policy | Inspections | Missed failures | Cost |
|---|---:|---:|---:|
| inspect nothing | 0 | 39 | 195,000 |
| rule flags | 134 | 3 | 48,500 |
| GBM top-k (k = 40, the budget) | 40 | 14 | 80,000 |
| GBM cost threshold (p ≥ 0.091, chosen on the calibration block) | 107 | 8 | 66,750 |

  When capacity is not limited, the two rules are cheaper. The test block happens to contain no
  heat-dissipation failures, which is the one mode the rules ignore. When capacity *is* limited, the
  GBM ranking roughly doubles the number of useful inspections.
* By product type: L has PR-AUC 0.637 and precision@24 = 0.75. M has PR-AUC 0.602 and precision@12 =
  0.50. H has no failures in the test block, so its ranking metrics are undefined. By failure mode,
  all OSF (21) and PWF (10) failures pass the threshold, against 4 of 10 TWF and 0 of 2 failures with
  no mode flag.

**Remaining useful life, C-MAPSS FD001**

| Model | Val RMSE (capped, 20 engines) | Official test RMSE [95% CI] | PHM08 score | Recall, lead ≥ 10 | Median lead | False alarms / engine-cycle |
|---|---:|---|---:|---:|---:|---:|
| Mean-life baseline | 31.5 | 36.8 [30.8, 43.1] | 23,170 | 0.70 | 36.5 | 0.0292 |
| Ridge | 18.2 | 19.3 [16.7, 22.3] | 640 | 1.00 | 24.0 | 0.0000 |
| **Histogram GBM** | **14.2** | **16.3 [13.9, 19.2]** | **407** | 1.00 | 29.5 | 0.0000 |

**Survival (100 training engines; censored copy has 38 censored).** The Kaplan–Meier median is 199
cycles with all failures observed, and still 199 after censoring. Treating censored engines as failures
gives 184.5, and dropping them gives 188. Weibull shape/scale: 4.41 / 225.0 on all data, 4.80 / 228.0 on
the censored copy. Cox hazard ratios per SD of early-life s4, s11 and s15: 1.66, 0.70, 1.07 (LR = 5.81 on
3 df, p ≈ 0.12, in-sample C = 0.585). Early-life sensor levels barely predict lifetime, so RUL has to
come from the degradation trend.

**Production (shadow mode, simulated).** Ingestion: 378 duplicates dropped, 3,360 Celsius readings
converted, 272 late events and 5 unrecoverable rows quarantined, 433 out-of-order events re-sorted and
877 missing sensors forward-filled. Alerts: 4,233 raw, of which 2,043 remain after dedup. No step ever
exceeded the budget of 3 inspections. Inspection precision was 0.868, and stream PR-AUC on resolved
labels was 0.849. After the injected torque drift, torque PSI was 0.350 → `retrain_review`, while ECE
stayed at 0.005. The feature-skew canary reached ECE 0.664 and PR-AUC 0.161 → `rollback` to `gbm-v2`.
The simulator produces 8.5 failures per step against a capacity of 3, so 1,255 alerts expired in the
queue. Budget size is a decision in its own right.

**Cleaning highlights (real data).** AI4I: 0 duplicates or out-of-range rows. 9 failures have no mode
flag and 18 rows have a mode flag without a failure (both kept, because the label wins). There are 19
RNF random failures. C-MAPSS: 7 near-constant sensors dropped (s1, s5, s6, s10, s16, s18, s19). A
median ± 8·MAD range rule *would have flagged 323 end-of-life readings*, which are the degradation
signal itself. It is logged as a diagnostic and not applied; a wide train envelope is used instead.

## Quick start

```bash
pip install -e ".[dev]"
reliability demo --out artifacts/runs               # synthetic data, no downloads (~25 s)
python scripts/download_data.py                     # real data -> data/raw (sha256-checked)
reliability validate --data data/raw                # contracts only; exit 2 on violation
reliability run --data data/raw --out artifacts/runs   # reproduces the committed sample run (~1 min)
reliability rollback --registry artifacts/runs/<run_id>/registry --reason "calibration alert"
uvicorn app.api:app                                 # read-only API over finished runs
```

## Validation gates

* Contracts fail loudly with `DataContractError`, and the CLI exits with code 2. This covers missing
  columns, non-binary labels, RUL truth length, an empty table after cleaning, and splits with too few
  failures.
* Leakage tests: label components never reach the features; UDI order holds; no engine is in both train
  and validation; trailing features are unchanged by shocks to future cycles; no post-failure rows;
  stream windows never cross a failure (repair).
* Recovery tests on known truth: logistic coefficients, Cox log-hazard ratios, Weibull shape/scale under
  censoring, the KM median under censoring, a GBM interaction that a linear model cannot fit, PAV and
  calibrators.
* Cross-checks run in CI only (`pytest.importorskip`): sklearn (logistic, ridge, isotonic, AP/AUC),
  lifelines (Cox, no ties), statsmodels (Cox with Breslow ties).
* Tests: 68 passed, 0 failed in the sandbox harness. 6 optional-library cross-checks and the 2 API tests
  were skipped because sklearn, scipy, statsmodels, lifelines and fastapi are not installed there.

## Repository layout

```
configs/default.yaml      strict config (extra keys rejected, cross-field rules)
src/reliability/          config, contracts, io, synthetic, cleaning, features, models, calibration,
                          evaluation, survival, stream, production, monitoring, pipeline, report, cli
tests/                    unit, leakage, recovery, edge-case, reproducibility, CLI, API (+ fixtures/)
app/api.py                read-only FastAPI over finished runs
scripts/download_data.py  official URLs + sha256
reports/                  technical_design.md, model_card.md, business_memo.md
artifacts/sample_run/     committed run d942e82f96f6 (report.html, results.json, CSVs, charts, registry)
RUNBOOK.md                schedule, monitoring thresholds, failure modes, rollback, release checklist
```

## Limitations

* AI4I is synthetic, and its label is close to a deterministic function of the inputs. That is why
  boosting does so well. Real failures are noisier.
* The test sets are small: 39 failures, 100 test engines and 20 validation engines. Read the intervals,
  not the point estimates.
* The AI4I task is point-in-time risk for the current process: median inspection lead in the stream is
  0 steps. Lead-time planning comes from the C-MAPSS RUL model.
* C-MAPSS FD001 has one operating condition and one fault mode. Other subsets (FD002–FD004) were not
  evaluated.
* The cost ratio is a configuration choice, not an estimate. The threshold has to be chosen again
  whenever the ratio changes.

## References

Matzka, S. (2020). *Explainable AI for predictive maintenance applications* (AI4I 2020 dataset), UCI ML
Repository. Saxena, A., Goebel, K., Simon, D., Eklund, N. (2008). *Damage propagation modeling for
aircraft engine run-to-failure simulation*, PHM08. Kaplan & Meier (1958); Cox (1972); Breslow (1974);
Zadrozny & Elkan (2002) on isotonic calibration; Platt (1999).

---

Built by Alan Varkey · [Portfolio](https://alanvark.github.io/ds-portfolio/) · [LinkedIn](https://www.linkedin.com/in/alanvarkey1) · [GitHub](https://github.com/AlanVark). One of eight projects in [ds-portfolio](https://github.com/AlanVark/ds-portfolio).
