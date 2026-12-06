# Predictive maintenance report - run `d942e82f96f6`

Data: real (AI4I 2020 synthetic in origin; C-MAPSS FD001 simulated).

## What this means

- Under a budget of 40 inspections per 2,000 processes, the GBM ranking fills 62% of inspection slots with real failures versus 32% for the rule baseline (39 test failures). Paired bootstrap difference +0.30 [+0.12, +0.48]: the GBM advantage is clear of zero.
- Without a budget, the two simple rules cost less than the GBM threshold at the illustrative 20:1 cost ratio (48,500 vs 66,750) - the test block has no heat-dissipation failures, the one mode the rules ignore. Use the model to rank under a fixed budget, keep the rules as a guard-rail, and re-choose the threshold whenever the cost ratio or the failure mix changes.
- Recalibration (isotonic, fit on the calibration block) did not help on the test block: Brier 0.0103 -> 0.0108, ECE 0.0041 -> 0.0073. The boosted model was already close to calibrated and the failure rate drifts between blocks (2.25% -> 1.95%). The calibrator stays in the serving path as a guard, and live calibration is monitored.
- For engines, the GBM RUL model has test RMSE 16.3 cycles vs 36.8 for the mean-life baseline (2.3x lower). On 20 held-out engines, 100% of failures were flagged at least 10 cycles ahead (median lead 30 cycles) with no early false alarms; that is a small sample.
- Censoring matters: treating truncated engines as failures gives a median life of 184 cycles; Kaplan-Meier with censoring gives 199 (all-observed truth 199). Early-life sensor levels barely predict lifetime (Cox likelihood-ratio p = 0.12), so RUL has to come from the degradation trend.
- All data are synthetic (AI4I 2020) or simulated (C-MAPSS, telemetry stream). Nothing here is a validated safety or engineering claim; costs are illustrative units, not realised savings.

## Cleaning log

| table | rule | rows | action | detail |
|---|---|---|---|---|
| ai4i | missing_values | 0 | dropped | row lacks a sensor reading, type, id or label |
| ai4i | duplicate_rows | 0 | dropped | exact duplicate rows |
| ai4i | duplicate_udi | 0 | dropped (kept first) | same UDI with conflicting values |
| ai4i | out_of_order_udi | 0 | re-sorted | UDI is the time order of processes |
| ai4i | unit_inferred_celsius:air_temp_k | 0 | converted C->K | values < 100 interpreted as deg C |
| ai4i | unit_inferred_celsius:process_temp_k | 0 | converted C->K | values < 100 interpreted as deg C |
| ai4i | range:air_temp_k | 0 | dropped | outside [285.0, 315.0] |
| ai4i | range:process_temp_k | 0 | dropped | outside [295.0, 325.0] |
| ai4i | range:rpm | 0 | dropped | outside [1000.0, 3000.0] |
| ai4i | range:torque_nm | 0 | dropped | outside [0.0, 100.0] |
| ai4i | range:tool_wear_min | 0 | dropped | outside [0.0, 300.0] |
| ai4i | unit_conversion_K_to_C | 10000 | derived | air/process temperature in deg C = K - 273.15 (differences unchanged) |
| ai4i | label_failure_without_mode | 9 | kept (label wins) | Machine failure = 1 but no TWF/HDF/PWF/OSF/RNF flag |
| ai4i | label_mode_without_failure | 18 | kept (label wins) | a mode flag (documented RNF quirk) is set but Machine failure = 0 |
| ai4i | label_rnf_random_failures | 19 | kept, flagged | RNF = documented 0.1% random failures; not predictable from sensors |
| ai4i | label_columns_excluded_from_features | 5 | excluded | TWF/HDF/PWF/OSF/RNF are components of the label (leakage) |
| ai4i | rows_kept | 10000 | kept | of 10000 |
| cmapss_train | duplicate_unit_cycle | 0 | dropped (kept first) |  |
| cmapss_train | out_of_order_cycles | 0 | re-sorted within unit |  |
| cmapss_train | cycle_gaps | 0 | kept, logged | features use rows that exist; no rows invented |
| cmapss_test | duplicate_unit_cycle | 0 | dropped (kept first) |  |
| cmapss_test | out_of_order_cycles | 0 | re-sorted within unit |  |
| cmapss_test | cycle_gaps | 0 | kept, logged | features use rows that exist; no rows invented |
| cmapss | near_zero_variance_sensors | 7 | dropped columns | s1, s5, s6, s10, s16, s18, s19 |
| cmapss | operating_settings | 3 | dropped columns | FD001 has a single operating condition; settings are noise |
| cmapss_train | diagnostic_mad_rule_would_flag | 323 | NOT applied | median +- 8.0*MAD would remove end-of-life degradation readings |
| cmapss_train | range_check_sensors | 0 | set missing, then forward-filled | outside the train plausibility envelope |
| cmapss_train | missing_readings | 0 | forward-filled within engine (past only) | 0 leading gaps filled with the train median (never back-filled) |
| cmapss_test | range_check_sensors | 0 | set missing, then forward-filled | outside the train plausibility envelope |
| cmapss_test | missing_readings | 0 | forward-filled within engine (past only) | 0 leading gaps filled with the train median (never back-filled) |

## AI4I classifier

| model | PR-AUC [95% CI] | ROC-AUC | precision@40 [95% CI] | recall@40 | Brier (cal.) | ECE (cal.) |
|---|---|---|---|---|---|---|
| Rule baseline (wear > limit, power band) | 0.291 [0.194, 0.429] | 0.965 | 0.325 [0.175, 0.475] | 0.333 | 0.0169 | 0.0029 |
| Logistic, L2 (IRLS) | 0.386 [0.241, 0.538] | 0.884 | 0.375 [0.250, 0.550] | 0.385 | 0.0160 | 0.0109 |
| Histogram GBM | 0.646 [0.488, 0.801] | 0.957 | 0.625 [0.450, 0.800] | 0.641 | 0.0108 | 0.0073 |

![PR curve](pr_curve.png)

![Calibration](calibration.png)

| GBM probabilities | Brier | ECE |
|---|---|---|
| platt | 0.0190 | 0.0180 |
| isotonic | 0.0108 | 0.0073 |
| uncalibrated | 0.0103 | 0.0041 |

### Costs (illustrative)

| policy (test block, 2,000 processes) | inspections | missed failures | cost (illustrative) |
|---|---|---|---|
| inspect nothing | 0 | 39 | 195,000 |
| rule flags | 134 | 3 | 48,500 |
| GBM top-k (k=40) | 40 | 14 | 80,000 |
| GBM cost threshold p >= 0.091 | 107 | 8 | 66,750 |

### By product type

| type | n | failures | rate | mean p | PR-AUC | precision@k | k | Brier | recall@thr |
|---|---|---|---|---|---|---|---|---|---|
| L | 1184 | 32 | 0.0270 | 0.0246 | 0.637 | 0.750 | 24 | 0.0140 | 0.781 |
| M | 595 | 7 | 0.0118 | 0.0189 | 0.602 | 0.500 | 12 | 0.0077 | 0.857 |
| H | 221 | 0 | 0.0000 | 0.0102 | n/a | n/a | 4 | 0.0021 | n/a |

### Failure modes

| mode | test failures | flagged at threshold | in top-k | mean p |
|---|---|---|---|---|
| TWF | 10 | 4 | 1 | 0.141 |
| HDF | 0 | 0 | 0 | n/a |
| PWF | 10 | 10 | 7 | 0.565 |
| OSF | 21 | 21 | 21 | 0.878 |
| RNF | 0 | 0 | 0 | n/a |
| no_mode_flag | 2 | 0 | 0 | 0.017 |

![Failure modes](failure_modes.png)

## C-MAPSS RUL

| model | val RMSE (capped, all cycles) | test RMSE [95% CI] | PHM08 score | recall, lead >= 10 | median lead | false alarms / engine-cycle |
|---|---|---|---|---|---|---|
| Mean-life baseline | 31.5 | 36.8 [30.8, 43.1] | 23,170 | 0.70 | 36.5 | 0.0292 |
| Ridge | 18.2 | 19.3 [16.7, 22.3] | 640 | 1.00 | 24.0 | 0.0000 |
| Histogram GBM | 14.2 | 16.3 [13.9, 19.2] | 407 | 1.00 | 29.5 | 0.0000 |

![Lead time](lead_time.png)

![RUL](rul_scatter.png)

## Survival

| quantity | value |
|---|---|
| engines / censored (truncation demo) | 100 / 38 |
| KM median life, all observed | 199 |
| KM median life, with censoring | 199 |
| naive median treating censored as failures | 184 |
| naive median dropping censored engines | 188 |
| Weibull shape / scale (all observed) | 4.41 / 225.0 |
| Weibull shape / scale (censored) | 4.80 / 228.0 |
| Cox covariates (mean of first cycles) | s4, s11, s15 |
| Cox hazard ratio per SD | 1.66, 0.70, 1.07 |
| Cox z-values | 1.52, -0.99, 0.30 |
| Cox LR statistic (3 df) / in-sample C | 5.81 / 0.585 |

![Survival](survival.png)

## Production (shadow mode)

| ingestion rule | rows | action |
|---|---|---|
| duplicate_event_id | 378 | dropped |
| unit_conversion_C_to_K | 3360 | converted |
| bad_timestamp_or_unit | 0 | quarantined |
| late_beyond_skew | 272 | quarantined |
| out_of_order_within_skew | 433 | re-sorted by event time |
| range_check | 178 | set missing |
| missing_sensor | 877 | forward-filled from same device |
| missing_without_history | 5 | quarantined |
| rows_accepted | 35723 | of 36378 |

| phase | ECE | score PSI | torque PSI | false-alarm rate | PR-AUC | action |
|---|---|---|---|---|---|---|
| before_drift | 0.0063 | 0.018 | 0.001 | 0.247 | 0.835 | none |
| after_drift | 0.0047 | 0.011 | 0.350 | 0.146 | 0.862 | retrain_review |

Canary `gbm-v3-feature-skew`: action rollback, rolled back to gbm-v2.