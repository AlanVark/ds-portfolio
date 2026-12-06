# Churn decision engine - run `bbf7069213f7`

Random forest (champion on calibration snapshots by pr_auc) reaches test ROC-AUC 0.784 vs 0.728 for the recency rule (paired difference 0.057, 95% CI [0.048, 0.065]); calibrated ECE 0.058.

Wave wave-2011-12-10: 392 offers + 108 holdout, status **PENDING_HUMAN_APPROVAL**.

## Cleaning log

| # | Rule | Action | Rows in | Affected | Rows out | Gross value affected |
|---|---|---|---|---|---|---|
| 1 | unparseable_row | drop | 1,067,371 | 0 | 1,067,371 | 0 |
| 2 | sheet_overlap | drop | 1,067,371 | 22,523 | 1,044,848 | 500,217 |
| 3 | exact_duplicate | drop | 1,044,848 | 11,812 | 1,033,036 | 60,735 |
| 4 | cancellation | move | 1,033,036 | 19,104 | 1,013,932 | 1,462,798 |
| 5 | bad_debt_adjustment | drop | 1,013,932 | 6 | 1,013,926 | 169,738 |
| 6 | non_product_stockcode | drop | 1,013,926 | 4,624 | 1,009,302 | 821,337 |
| 7 | non_positive_quantity | drop | 1,009,302 | 3,391 | 1,005,911 | 0 |
| 8 | non_positive_price | drop | 1,005,911 | 2,571 | 1,003,340 | 0 |
| 9 | extreme_quantity | drop | 1,003,340 | 7 | 1,003,333 | 252,683 |
| 10 | missing_customer_id | exclude | 1,003,333 | 226,761 | 776,572 | 2,575,279 |
| 11 | country_normalized | fix | 776,572 | 16,503 | 776,572 | 607,365 |
| 12 | customer_id_pseudonymised | fix | 776,572 | 776,572 | 776,572 | 16,815,900 |

## Test metrics

| Model (test snapshots) | ROC-AUC [95% CI] | PR-AUC | Top-10% precision | Top-10% lift | Brier | ECE |
|---|---|---|---|---|---|---|
| Recency rule (baseline) | 0.728 [0.717, 0.740] | 0.756 | 79.5% | 1.37 | 0.207 | 0.049 |
| Logistic L2 (IRLS) | 0.770 [0.759, 0.780] | 0.773 | 80.2% | 1.38 | 0.192 | 0.080 |
| Random forest | 0.784 [0.775, 0.795] | 0.803 | 87.6% | 1.51 | 0.194 | 0.101 |
| Histogram GBM | 0.787 [0.777, 0.798] | 0.808 | 87.6% | 1.51 | 0.199 | 0.128 |
| Random forest + calibration | 0.784 | 0.803 | 87.6% | 1.51 | 0.185 | 0.058 |

## Customer-grouped variant

| Evaluation | ROC-AUC | PR-AUC |
|---|---|---|
| Temporal split (customers may recur) | 0.789 | 0.811 |
| Temporal + customer-grouped (unseen customers) | 0.785 | 0.809 |
| Recency baseline, grouped | 0.735 | 0.773 |

## Calibration by cohort

| Cohort | Value | n | Mean predicted | Observed | Brier | ECE | ROC-AUC |
|---|---|---|---|---|---|---|---|
| snapshot | 2011-06-01 | 4,324 | 64.4% | 63.4% | 0.168 | 0.028 | 0.796 |
| snapshot | 2011-07-01 | 4,313 | 64.5% | 61.4% | 0.174 | 0.039 | 0.793 |
| snapshot | 2011-08-01 | 4,325 | 63.5% | 56.9% | 0.188 | 0.066 | 0.785 |
| snapshot | 2011-09-01 | 4,323 | 63.0% | 50.5% | 0.211 | 0.125 | 0.764 |
| country_group | UK | 15,786 | 64.0% | 58.4% | 0.184 | 0.056 | 0.784 |
| country_group | non-UK | 1,499 | 61.8% | 53.6% | 0.194 | 0.082 | 0.782 |
| tenure | tenure 180-365d | 5,433 | 72.8% | 71.7% | 0.160 | 0.031 | 0.761 |
| tenure | tenure <180d | 2,762 | 73.1% | 60.2% | 0.219 | 0.128 | 0.721 |
| tenure | tenure >=365d | 9,090 | 55.7% | 49.2% | 0.190 | 0.065 | 0.792 |
| single_purchase | one order | 4,162 | 84.4% | 80.8% | 0.152 | 0.037 | 0.629 |
| single_purchase | repeat | 13,123 | 57.3% | 50.8% | 0.196 | 0.065 | 0.776 |

## Uplift (Hillstrom, randomized; separate from churn)

Hillstrom randomized email test (Mens E-Mail vs No E-Mail, outcome visit): ATE on holdout 7.63%. Rank correlation between risk and X-learner uplift: -0.103; the two top-20% sets share 3% of customers. Target-all would yield 3,251 incremental visits but needs 5x the contact budget.

| Policy (budget 20%) | Incremental visits / 1,000 | 95% CI | Incremental, population 42,613 | vs risk / 1,000 | Qini coef x1000 |
|---|---|---|---|---|---|
| Target by risk | 51.3 | [38.3, 66.8] | 437 | - | -1.73 |
| T-learner uplift | 91.9 | [71.4, 112.6] | 784 | 39.5 [13.6, 65.8] | 0.40 |
| X-learner uplift | 94.6 | [70.9, 118.5] | 806 | 41.8 [16.0, 70.6] | 0.50 |
| Random | 84.3 | [64.1, 106.2] | 718 | 32.9 [9.3, 56.1] | -0.19 |

![Qini](qini.png)
![Uplift by risk decile](uplift_decile.png)

## Experiment design

Holdout test of the offer among targeted customers: baseline churn 37.1%, relative MDE 10% -> 33.4%; alpha 0.05, power 0.8, holdout share 20%: n = 8,096 (6,477 offer / 1,619 holdout). One wave of 500 gives power 11%; 17 waves needed. A single wave can only detect a 38% relative reduction.

## Monitoring

| Feature | PSI | Status |
|---|---|---|
| tenure_days | 1.905 | alert |
| ipi_std_days | 0.829 | alert |
| q4_spend_share | 0.587 | alert |
| log_n_invoices | 0.578 | alert |
| ipi_mean_days | 0.515 | alert |
| single_purchase | 0.333 | alert |
| recency_days | 0.111 | warn |
| spend_trend | 0.097 | ok |

Alerts: ['feature drift: tenure_days PSI=1.905', 'feature drift: ipi_std_days PSI=0.829', 'feature drift: q4_spend_share PSI=0.587', 'feature drift: log_n_invoices PSI=0.578', 'feature drift: ipi_mean_days PSI=0.515', 'feature drift: single_purchase PSI=0.333']

Money figures are illustrative assumptions. SHAP is not causal.