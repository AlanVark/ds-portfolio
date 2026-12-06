# Model card: 90-day churn risk (champion `random_forest`, Platt-calibrated)

Run `bbf7069213f7` (`artifacts/sample_run/bbf7069213f7/`). Every number below is copied from that run's
`results.json`.

## Intended use
Rank currently active customers of a UK-based online wholesaler/gift retailer by the probability that they place
no order in the next 90 days, as one input to a retention offer proposal that a named person approves. Not for
credit, pricing, eligibility or any decision that withholds service. Not a measure of how a customer will respond
to an offer (see the uplift section of the report).

## Data
UCI Online Retail II (CC BY 4.0), 2009-12-01 to 2011-12-09, cleaned as documented in the report
(1,067,371 raw rows -> 776,572 purchase lines, 5,852 pseudonymised customers). Population per monthly snapshot:
customers with an order in the prior 365 days. Fit: 9 snapshots 2010-03..2010-11 (25,779 rows, churn 47.3%);
calibration: 2011-02, 2011-03 (8,481 rows, 64.3%); test: 2011-06..2011-09 (17,285 rows, 58.0%).
Customers without an id (226,761 raw rows) are not represented.

## Model
Random forest of 60 numpy histogram trees (depth 8, min leaf 20, half the features per node, 70% bootstrap),
balanced class weights, then Platt scaling fitted on the calibration snapshots (chosen over isotonic by
cross-fitted Brier 0.1733 vs 0.1737). Chosen as champion by calibration-snapshot PR-AUC (0.8308; the logistic
model tied at 0.8308 to four decimals; GBM 0.8270). Features: 20 behavioural/time features + 7 country
indicators; no customer id.

## Metrics on held-out test snapshots

| Model | ROC-AUC [95% CI] | PR-AUC | Top-10% precision | Brier | ECE |
|---|---|---|---|---|---|
| Recency rule (baseline) | 0.728 [0.717, 0.740] | 0.756 | 79.5% | 0.207 | 0.049 |
| Logistic L2 (IRLS) | 0.770 [0.759, 0.780] | 0.773 | 80.2% | 0.192 | 0.080 |
| Random forest (raw) | 0.784 [0.775, 0.795] | 0.803 | 87.6% | 0.194 | 0.101 |
| Histogram GBM | 0.787 [0.777, 0.798] | 0.808 | 87.6% | 0.199 | 0.128 |
| **Random forest + Platt (deployed)** | 0.784 | 0.803 | 87.6% | **0.185** | **0.058** |

CIs: customer-cluster bootstrap, 200 draws, 4,674 customers. Random forest minus baseline: ROC-AUC +0.057
[0.048, 0.065]; top-10% precision +8.4 pp [5.5, 11.0]. Customer-grouped check (customers never seen in training,
5,113 test rows): ROC-AUC 0.785 vs 0.790 for the temporally trained model on the same rows, so the model is not
memorising customers.

## Metrics by segment (calibrated champion, test snapshots)

| Segment | n | Mean predicted | Observed | ECE | ROC-AUC |
|---|---|---|---|---|---|
| Snapshot 2011-06 | 4,324 | 64.4% | 63.4% | 0.028 | 0.796 |
| Snapshot 2011-09 | 4,323 | 63.0% | 50.5% | 0.125 | 0.764 |
| UK | 15,786 | 64.0% | 58.4% | 0.056 | 0.784 |
| Non-UK | 1,499 | 61.8% | 53.6% | 0.082 | 0.782 |
| Tenure < 180 days | 2,762 | 73.1% | 60.2% | 0.128 | 0.721 |
| Tenure >= 365 days | 9,090 | 55.7% | 49.2% | 0.065 | 0.792 |
| One order so far | 4,162 | 84.4% | 80.8% | 0.037 | 0.629 |
| Repeat customers | 13,123 | 57.3% | 50.8% | 0.065 | 0.776 |

## Calibration
Class weighting makes raw scores miscalibrated (test ECE 0.101). Platt scaling reduces it to 0.058, but the
calibrator was fitted on February/March snapshots with a 64% base rate; by the September snapshot the model
over-predicts churn by 12.5 points, because customers return for the Q4 peak. Recalibrate monthly on the
newest mature snapshot; never read the probability as a stable "true" churn rate across seasons.

## Explanations
Permutation-sampling Shapley values on the log-odds score (efficiency error 8.9e-16); the GBM's largest
contributors are lifetime orders, typical days between orders, 90-day spend and tenure. These are
associations in historical data. They are **not causal** and are not advice on what to change.

## Fairness, privacy and limitations
* **Country is a feature and a proxy** for nationality and language. Non-UK customers are 10% of the scored
  cohort but are selected at 26.1% vs 10.2% for UK customers, because they are larger accounts and the policy
  weights by spend, not because of higher risk (mean P(churn) 60.3% vs 60.5%). The selection-rate table is
  part of the approval checklist; a per-group cap or removing country are documented options.
* Single-order customers are ranked poorly (ROC-AUC 0.629): with one order there is little behaviour to learn.
* Tenure and lifetime counts are left-censored by the data start; the scoring cohort drifts on them
  (PSI up to 1.9). Retrain as history accumulates.
* The label treats a 90-day gap as churn. Wholesale buyers with long cycles are mislabelled.
* Pseudonymisation uses a salted hash; the salt must be secret in production. The public sample uses a demo
  salt. The data contains no names or addresses; country is the only quasi-identifier kept.
* Guest checkouts (no id) are invisible to the model; the policy can never target them.
