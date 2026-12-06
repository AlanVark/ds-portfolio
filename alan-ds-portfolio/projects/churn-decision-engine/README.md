# Churn decision engine: risk is not response

**Decision this supports:** a retention team can send about 500 offers a month. Which customers should get
one? The engine separates two questions that are often mixed up:

* **Who is likely to lapse?** This is churn risk, learned from real transactions (UCI Online Retail II).
* **Who will change behaviour because of the offer?** This is causal uplift. It can only be learned from a
  randomized test. Here a separate public experiment (Hillstrom) is used, and its outcomes are never used as
  churn labels.

It writes a calibrated risk ranking and a budget-limited offer proposal with a built-in random holdout. A person
must approve the proposal. It also writes an experiment design for measuring the real save rate.

> Data is public (Online Retail II, CC BY 4.0; Hillstrom MineThatData) or synthetic. All money figures are
> illustrative assumptions, not measured or realised impact.

## Results (sample run `bbf7069213f7`, all numbers from `artifacts/sample_run/bbf7069213f7/results.json`)

**Churn risk, held-out test months Jun-Sep 2011 (17,285 customer-snapshots, base churn rate 58.0%)**

| Model (numpy) | ROC-AUC [95% CI] | PR-AUC | Top-10% precision | Top-10% lift | Brier | ECE |
|---|---|---|---|---|---|---|
| Recency rule (baseline) | 0.728 [0.717, 0.740] | 0.756 | 79.5% | 1.37 | 0.207 | 0.049 |
| Logistic L2 (IRLS) | 0.770 [0.759, 0.780] | 0.773 | 80.2% | 1.38 | 0.192 | 0.080 |
| Random forest | 0.784 [0.775, 0.795] | 0.803 | 87.6% | 1.51 | 0.194 | 0.101 |
| Histogram GBM | 0.787 [0.777, 0.798] | 0.808 | 87.6% | 1.51 | 0.199 | 0.128 |
| **Random forest + Platt (champion, deployed)** | 0.784 | 0.803 | 87.6% | 1.51 | **0.185** | **0.058** |

* The champion was chosen on the calibration months by PR-AUC, not on test. Random forest and logistic tied
  at 0.8308; GBM scored 0.8270. Champion minus baseline: ROC-AUC +0.057 [0.048, 0.065] and top-10% precision
  +8.4 pp [5.5, 11.0]. CIs come from a customer-cluster bootstrap (200 draws).
* Customers never seen in training (customer-grouped split, 5,113 rows): ROC-AUC 0.785, vs 0.790 on the same
  rows from the temporal model. There is no sign that the model memorises customers.
* Calibration drifts with the season. ECE is 0.028 for the June snapshot and 0.125 for September, so the
  runbook recalibrates every month.

**Uplift, Hillstrom randomized holdout (21,307 customers; Mens E-Mail vs none; outcome = visit; budget 20%)**

| Targeting rule | Incremental visits per 1,000 emails [95% CI] | Qini coefficient (x1000) |
|---|---|---|
| By risk (least likely to visit without email) | 51.3 [38.3, 66.8] | -1.73 |
| Random | 84.3 [64.1, 106.2] | -0.19 |
| T-learner uplift | 91.9 [71.4, 112.6] | 0.40 |
| X-learner uplift | 94.6 [70.9, 118.5] | 0.50 |

X-learner minus risk targeting: +41.8 per 1,000 [16.0, 70.6]. Risk and uplift scores have rank correlation
-0.10, and their top-20% sets share 3.5% of customers. **Targeting by risk is not targeting by uplift.**
The uplift learners are not significantly better than random on this dataset, because the effect varies
little between customers. The robust finding is that risk targeting is clearly worse.

**Decision output (scoring date 2011-12-10):** 4,260 active customers scored. 500 selected by
calibrated P(churn) x 12-month value: 392 offers plus 108 random holdout, status `PENDING_HUMAN_APPROVAL`.
Selection rate is 26.1% for non-UK customers and 10.2% for UK customers, with the same mean risk (60.3% vs
60.5%). The gap comes from the value weighting and is flagged for review. To detect a 10% relative churn
reduction in the selected group (37.1% -> 33.4%) the test needs 8,096 customers, which is 17 waves. One wave
has 11% power.

## Data cleaning (Online Retail II is famous for needing it)

| # | Rule | Action | Rows affected | Rows out |
|---|---|---|---:|---:|
| 1 | unparseable row | drop | 0 | 1,067,371 |
| 2 | sheet overlap (2010-12-01..09 appears in both Excel sheets; verified identical) | drop | 22,523 | 1,044,848 |
| 3 | exact duplicate (all 8 columns) | drop | 11,812 | 1,033,036 |
| 4 | cancellation (`C` invoice) | move to returns table | 19,104 | 1,013,932 |
| 5 | bad-debt adjustment (`A` invoice) | drop | 6 | 1,013,926 |
| 6 | non-product StockCode (POST, DOT, M, m, C2, C3, D, S, B, BANK CHARGES, ADJUST, ADJUST2, AMAZONFEE, PADS, CRUK, GIFT, TEST*, gift_0001_*) | drop | 4,624 | 1,009,302 |
| 7 | quantity <= 0 on a non-cancellation | drop | 3,391 | 1,005,911 |
| 8 | price <= 0 | drop | 2,571 | 1,003,340 |
| 9 | quantity > 10,000 on one line | drop | 7 | 1,003,333 |
| 10 | missing customer id | exclude from customer modelling | 226,761 | 776,572 |
| 11 | country normalisation (EIRE, RSA, USA, Unspecified, European Community, Korea) | fix | 16,503 | 776,572 |
| 12 | customer id -> salted SHA-256 (raw id dropped) | fix | 776,572 | 776,572 |

Result: 776,572 purchase lines, 36,592 invoices, 5,852 pseudonymised customers, 2009-12-01 to 2011-12-09.
Every rule has a unit test, plus a test on a 342-row real sample (`tests/fixtures/`).

## Method in one screen

* **Snapshots and labels.** There are 19 monthly as-of dates (2010-03..2011-09) whose 90-day label window
  is fully observed. A customer is in the population if they ordered in the prior 365 days. `churned = 1`
  means no invoice in [t, t+90d).
* **Features (strictly before t).** RFM, tenure (capped at 365 days because the data starts Dec 2009),
  inter-purchase mean/std, overdue-vs-own-rhythm, spend trend, basket, product variety, 365-day return rate,
  Q4 spend share, season, and top-6 countries plus `other`.
* **Split.** Temporal with purging: fit 2010-03..11, calibration 2011-02..03, test 2011-06..09.
  Snapshots whose labels would look into the next block are dropped. A customer-grouped variant is run as well.
* **Models.** All are written in numpy: recency rule, L2 logistic regression fitted by IRLS, random forest and
  histogram gradient boosting. They use balanced class weights, then Platt or isotonic (PAV) calibration,
  chosen by cross-fitted Brier.
* **Explanations.** Exact linear SHAP for the logistic model. For the tree models, a permutation-sampling
  Shapley estimator, tested to be exact on a model with known additive structure. Each selected customer gets
  its top 3 reason codes. **SHAP explains the model, not causes.**
* **Uplift.** T-learner and X-learner on a randomized holdout, with Qini/uplift curves, policy value under
  budget with bootstrap CIs, and a risk-vs-uplift comparison.
* **Experiment.** Analytic two-proportion sample size, power and MDE per wave, an SRM test and guardrails.
* **Production.** Batch feature table, json+npz model registry (sha256-checked, no pickle), scoring CLI that
  reproduces the pipeline scores exactly, PSI drift on features and score, unknown-category handling, and
  approval-gated export.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                    # 80+ tests; sklearn/scipy cross-checks run when installed
churn-engine demo                         # synthetic data, no download, full pipeline -> artifacts/runs/<run_id>/
python scripts/download_data.py --csv     # official URLs, sha256-verified, into data/raw/
export CHURN_ID_SALT=change-me            # pseudonymisation salt (demo salt used if unset)
churn-engine run --data data/raw/online_retail_II.csv.gz --hillstrom data/raw/hillstrom.csv
churn-engine score --data data/raw/online_retail_II.csv.gz --run-dir artifacts/runs/$(cat artifacts/runs/LATEST)
churn-engine design --p-churn 0.37 --n-available 500
```

Docker: `docker build -t churn-engine . && docker run --rm churn-engine` (demo). The read-only API is
`uvicorn app.api:app`, with `/runs`, `/runs/latest`, `/runs/{id}/report` and `/runs/{id}/recommendations`.

## Pipeline

```
raw csv/xlsx -> contract -> cleaning log -> monthly snapshots (features < t, labels [t, t+90d), mature only)
   -> temporal split (fit | calib | test, purged) + customer-grouped variant
   -> baseline, logistic IRLS, random forest, histogram GBM (class-weighted)
   -> champion on calib -> Platt/isotonic -> test metrics + cluster bootstrap + cohort calibration
   -> SHAP (linear exact / permutation sampling) -> value curves (illustrative)
Hillstrom (separate) -> T/X-learner -> Qini, policy value vs risk vs random
scoring cohort -> calibrated risk -> reason codes -> budgeted offers + holdout (PENDING approval) -> PSI drift
   -> artifacts/runs/<run_id>/{results.json, report.html, report.md, *.csv, *.png, models/}
```

`run_id` = sha256(data + config + version)[:12]. Run folders are immutable, and a `LATEST` pointer names the
current run.

## Validation gates and leakage tests

| Check | Test |
|---|---|
| No future data in features | `test_injected_future_records_do_not_change_features` (and a past record does change them) |
| Ids/labels cannot be features | `test_feature_contract_rejects_ids_labels_and_nans`, pipeline leakage checks |
| Label maturity and half-open window | `test_only_mature_snapshots_are_returned`, `test_label_window_is_half_open_and_exact` |
| Temporal order and purging | `test_temporal_split_orders_blocks_and_purges_overlapping_label_windows` |
| Customer memorisation | grouped variant, `overlap_customers == 0` |
| Calibration | Platt/PAV recovery tests, cohort table |
| SHAP correctness | exact on additive functions and on a boosted-stump GBM; efficiency to 1e-9 |
| Uplift recovery | T/X-learner correlate > 0.6 with the known synthetic effect; uplift beats risk targeting |
| Drift / unknown categories | PSI tests, monitor alerts, `country_other` mapping, scoring with an unseen country |
| Registry | exact round trip for every model, tamper detection, no pickle files |
| Human approval | export raises until a named approver signs; holdout rows never exported |

## Repository layout

```
configs/default.yaml        strict pydantic config (cleaning rules, snapshots, models, decision, uplift, monitoring)
src/churn_engine/           io, contracts, cleaning, features, models, metrics, calibration, explain, uplift,
                            experiment, decision, monitoring, registry, scoring, synthetic, pipeline, report, cli
tests/                      unit, leakage, recovery, edge-case, integration, CLI and API tests + 29 KB real fixture
app/api.py                  read-only FastAPI over finished runs
scripts/download_data.py    official URLs + sha256
artifacts/sample_run/       committed real-data run (report.html is self-contained)
reports/                    technical_design.md, model_card.md, business_memo.md
RUNBOOK.md                  schedule, monitoring thresholds, failure modes, rollback, release checklist
```

## Limitations

* The retail data contains no offers, so the retail save rate is unknown. Until the holdout waves are pooled,
  the value ranking assumes a constant save rate, which is exactly the assumption Hillstrom warns against.
* Hillstrom is another business, another intervention (email) and another outcome (visit). It shows the
  method and the size of the risk/uplift gap, not retail effects.
* Country is a model feature and a proxy for nationality. Selection rates differ by country group (see model
  card).
* Left-censored history: tenure and lifetime counts drift in the scoring cohort (6 PSI alerts). This is
  expected and is documented in the runbook.
* Single-order customers are hard to rank (ROC-AUC 0.629 within that group).
* Uplift model settings were compared on the holdout during development (four settings, same conclusion), so
  the uplift-learner numbers are slightly optimistic. The risk-vs-uplift conclusion does not depend on them.

## References

Chen, D. (2019) *Online Retail II*, UCI ML Repository; Hillstrom, K. (2008) MineThatData E-Mail Analytics
Challenge; Künzel et al. (2019) *Metalearners for estimating heterogeneous treatment effects* (PNAS);
Radcliffe (2007) *Using control groups to target on predicted lift* (Qini); Štrumbelj & Kononenko (2014)
*Explaining prediction models and individual predictions with feature contributions*; Lundberg & Lee (2017)
*A unified approach to interpreting model predictions*; Niculescu-Mizil & Caruana (2005) *Predicting good
probabilities with supervised learning*.

---

Built by Alan Varkey · [Portfolio](https://alanvark.github.io/ds-portfolio/) · [LinkedIn](https://www.linkedin.com/in/alanvarkey1) · [GitHub](https://github.com/AlanVark). One of eight projects in [ds-portfolio](https://github.com/AlanVark/ds-portfolio).
