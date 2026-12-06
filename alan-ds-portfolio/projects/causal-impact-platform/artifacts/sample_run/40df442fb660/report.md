# Causal impact report - run `40df442fb660`

**Recommendation: ROLL_OUT** - Interval excludes zero in the favourable direction and the point estimate clears the practical threshold.

Primary estimate (cohort-time DiD): -0.1853 $/unit [-0.2023, -0.1689]; simulated truth -0.1789.

## 1. Data cleaning

9372 raw rows -> 9342 analysed (30 dropped).

| Rule | Rows before | Rows dropped | Definition |
|---|---|---|---|
| out_of_range_week | 9372 | 6 | week missing, non-integer or outside [1, 520] |
| duplicate_station_week | 9366 | 6 | repeated station-week key; first record kept |
| missing_outcome | 9360 | 6 | 'cost_per_unit' is null |
| nonpositive_eligible_units | 9354 | 6 | eligible units missing, zero or negative |
| impossible_labor_hours | 9348 | 6 | hours < 0, hours/unit > 0.1, or within-station robust |z| of log(hours/unit) > 8.0 |

## 2. Estimator comparison

Naive pre/post misses the simulated truth by -0.041 $/unit; cohort-time DiD by -0.006

| Estimator | Estimand | Estimate | 95% CI | Truth | Error |
|---|---|---|---|---|---|
| Naive pre/post (adopters only) | ATT, all post-adoption weeks | -0.2201 | - | -0.1789 | -0.0411 |
| Two-way fixed effects (CR1 by station) | ATT, all post-adoption weeks | -0.1670 | [-0.1752, -0.1588] | -0.1789 | 0.0119 |
| Cohort-time DiD (bootstrap) | ATT, all post-adoption weeks | -0.1853 | [-0.2023, -0.1689] | -0.1789 | -0.0063 |
| Naive difference in means (station level) | ATT, post window weeks >= 54 | -0.2210 | [-0.2425, -0.1996] | -0.1827 | -0.0383 |
| Regression adjustment (OLS, CR1 by station) | ATT, post window weeks >= 54 | -0.1821 | [-0.1936, -0.1705] | -0.1827 | 0.0006 |
| IPW, Hajek (trimmed, bootstrap) | ATT, post window weeks >= 54, trimmed | -0.1632 | [-0.1883, -0.1416] | -0.1724 | 0.0093 |
| AIPW, doubly robust (trimmed, bootstrap) | ATT, post window weeks >= 54, trimmed | -0.1660 | [-0.1829, -0.1443] | -0.1724 | 0.0065 |

![Estimator comparison](estimator_comparison.png)

## 3. Event study

The effect deepens with exposure: -0.079 $/unit at adoption, -0.203 after 16 weeks

![Event study](event_study.png)

## 4. Rollout by cohort and segment

| Group | ATT | 95% CI | Truth | Recommendation |
|---|---|---|---|---|
| cohort g=30 | -0.2062 | [-0.2343, -0.1787] | -0.1934 | ROLL_OUT |
| cohort g=42 | -0.1823 | [-0.2110, -0.1497] | -0.1764 | ROLL_OUT |
| cohort g=54 | -0.1487 | [-0.1783, -0.1209] | -0.1544 | ROLL_OUT |
| segment large | -0.2128 | [-0.2351, -0.1908] | -0.1964 | ROLL_OUT |
| segment small | -0.1164 | [-0.1422, -0.0900] | -0.1284 | ROLL_OUT |

## 5. Identification gates

| Gate | Result |
|---|---|
| pretrend | pass |
| placebo_covers_zero | pass |
| overlap | pass |

| Check | Value |
|---|---|
| Pre-trend joint test p | 0.646 |
| Placebo ATT [95% CI] | -0.0071 [-0.0201, 0.0084] |
| Max |SMD| pre-period covariates (cohort vs never) | 1.985 |
| Linear pre-trend slope ($/unit/week) | 0.00067 |
| Trend-adjusted avg post effect | -0.1715 |
| Breakdown trend slope ($/unit/week) | -0.01838 |

## 6. Overlap and balance (station-level estimators)

Size drives adoption: 32 of 120 stations fall outside the trimming bounds; weighted controls are worth 9 stations

![Propensity overlap](propensity_overlap.png)

| Measure | Value |
|---|---|
| Stations (adopters / non-adopters) | 72 / 48 |
| Trimming bounds | [0.05, 0.95] |
| Trimmed adopters / non-adopters | 22 / 10 |
| Effective sample size, weighted non-adopters | 8.6 |
| Propensity range | 0.003 to 1.000 |

| Covariate | Mean adopters | Mean non-adopters | Weighted non-adopters | SMD before | SMD after |
|---|---|---|---|---|---|
| log1p_pre_eligible_units | 0.520 | -0.780 | 0.255 | 1.669 | -0.157 |
| log1p_pre_labor_hours | 0.497 | -0.745 | 0.233 | 1.544 | -0.143 |
| y_pre | -0.309 | 0.463 | -0.188 | -0.817 | 0.062 |

## 7. Sensitivity to unmeasured confounding

| Measure | Value |
|---|---|
| Standardised difference d (AIPW / SD control) | -3.221 |
| Approximate risk ratio exp(0.91|d|) | 18.753 |
| E-value, point estimate | 37.00 |
| E-value, CI limit nearest zero | 25.07 |
| gamma x delta needed to explain away | 0.1660 |
| ... relative to shift from all observed covariates | 3.01 |

| gamma ($/unit) | delta | bias | adjusted AIPW | explained away |
|---|---|---|---|---|
| 0.020 | 0.10 | 0.0020 | -0.1640 | no |
| 0.020 | 0.30 | 0.0060 | -0.1600 | no |
| 0.020 | 0.50 | 0.0100 | -0.1560 | no |
| 0.050 | 0.10 | 0.0050 | -0.1610 | no |
| 0.050 | 0.30 | 0.0150 | -0.1510 | no |
| 0.050 | 0.50 | 0.0250 | -0.1410 | no |
| 0.100 | 0.10 | 0.0100 | -0.1560 | no |
| 0.100 | 0.30 | 0.0300 | -0.1360 | no |
| 0.100 | 0.50 | 0.0500 | -0.1160 | no |

## 8. Real-data validation: Hillstrom e-mail experiment

Confounding biases the naive visit effect by +3.82 pp; AIPW cuts it to +0.88 pp

Randomized customers: 64000; confounded observational sample: 31961 (21258 e-mailed, 10703 controls); 200 bootstrap draws.

![Hillstrom validation](hillstrom_validation.png)

| Outcome | Estimator | Estimate | 95% CI | Bias vs benchmark | Bias 95% CI |
|---|---|---|---|---|---|
| visit | RCT ATE (full randomized sample) | 6.09 | [5.54, 6.63] | - | - |
| visit | Experimental benchmark ATT (target) | 6.28 | [5.61, 6.97] | 0 | - |
| visit | naive (confounded sample) | 10.10 | [9.33, 10.79] | 3.82 | [3.12, 4.40] |
| visit | regression (confounded sample) | 6.88 | [5.94, 7.91] | 0.60 | [-0.28, 1.52] |
| visit | ipw (confounded sample) | 7.18 | [6.22, 8.46] | 0.90 | [0.07, 2.07] |
| visit | aipw (confounded sample) | 7.16 | [6.15, 8.39] | 0.88 | [0.06, 2.03] |
| conversion | RCT ATE (full randomized sample) | 0.50 | [0.35, 0.64] | - | - |
| conversion | Experimental benchmark ATT (target) | 0.53 | [0.35, 0.74] | 0 | - |
| conversion | naive (confounded sample) | 0.80 | [0.63, 1.03] | 0.28 | [0.10, 0.44] |
| conversion | regression (confounded sample) | 0.66 | [0.43, 0.94] | 0.14 | [-0.06, 0.34] |
| conversion | ipw (confounded sample) | 0.59 | [0.29, 0.92] | 0.06 | [-0.22, 0.33] |
| conversion | aipw (confounded sample) | 0.58 | [0.30, 0.92] | 0.06 | [-0.21, 0.32] |
| spend | RCT ATE (full randomized sample) | 0.597 | [0.376, 0.817] | - | - |
| spend | Experimental benchmark ATT (target) | 0.647 | [0.393, 0.956] | 0 | - |
| spend | naive (confounded sample) | 0.980 | [0.718, 1.296] | 0.333 | [0.114, 0.545] |
| spend | regression (confounded sample) | 0.828 | [0.391, 1.310] | 0.181 | [-0.229, 0.505] |
| spend | ipw (confounded sample) | 0.530 | [-0.538, 1.240] | -0.117 | [-1.131, 0.446] |
| spend | aipw (confounded sample) | 0.526 | [-0.548, 1.246] | -0.121 | [-1.137, 0.449] |

| Rule | Rows before | Rows dropped | Rows fixed | Definition |
|---|---|---|---|---|
| missing_values | 64000 | 0 | 0 | null in a required column |
| zip_code_spelling | 64000 | 0 | 28776 | 'Surburban' relabelled 'Suburban' (kept) |
| invalid_category | 64000 | 0 | 0 | segment, zip_code or channel outside the documented values |
| invalid_binary | 64000 | 0 | 0 | a 0/1 field holds another value |
| recency_out_of_range | 64000 | 0 | 0 | recency must be an integer month in [1, 12] |
| negative_amount | 64000 | 0 | 0 | negative history or spend |
| spend_without_conversion | 64000 | 0 | 0 | spend > 0 recorded for a non-converting customer |

## Warnings

- 18 missing unit-periods (0.2%)
- pre-period covariate imbalance (max |SMD| = 1.99); levels are absorbed by station fixed effects, but consider covariate-conditional DiD if imbalance predicts trends
- propensity trimming removed 32 stations (22 adopters); IPW/AIPW target the trimmed ATT

Limitations: parallel trends and selection on observables are assumptions, not results; the simulator has a known data-generating process that real operations do not. Station data is synthetic; the Hillstrom check uses public data.