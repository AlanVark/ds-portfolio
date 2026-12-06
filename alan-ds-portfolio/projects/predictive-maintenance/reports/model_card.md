# Model card: failure-risk ranker (`gbm-v2`) and RUL regressor

Numbers are from run `d942e82f96f6` (`artifacts/sample_run/d942e82f96f6/results.json`).

## Intended use
* **Failure-risk ranker.** Orders devices for a capacity-limited inspection queue (default budget = 2%
  of devices per period) and gives a calibrated probability that the *current process* ends in failure.
  It is a decision-support ranking for a planner, not an automatic shutdown signal.
* **RUL regressor.** Estimates cycles to failure (capped at 125) for planning maintenance windows on
  engines like those in C-MAPSS FD001.
* **Out of scope:** safety-critical decisions, certification, warranty or liability decisions, and
  equipment or operating regimes not represented in the data (for example FD002–FD004 conditions).
  **No safety or engineering validation has been done.**

## Training data
* UCI AI4I 2020 (CC BY 4.0). **Synthetic**: generated from published failure rules. 10,000 processes,
  339 failures (3.39%). The split is time-ordered by UDI: train 1–6000 (255 failures), calibration
  6001–8000 (45), test 8001–10000 (39).
* NASA C-MAPSS FD001 (public domain). **Simulated** turbofan engines: 100 run-to-failure training
  engines (80 train / 20 validation, grouped by engine) and 100 official test engines.
* Features: Celsius temperatures, temperature difference, rpm, torque, tool wear, mechanical power,
  wear × torque and product type. For engines: 14 sensors × (value, mean, std and slope over 5 and 20
  cycles) + cycle = 99 features. **Not used as features:** TWF, HDF, PWF, OSF and RNF, which make up the
  label.

## Metrics (test sets)

| Ranker | Value |
|---|---|
| PR-AUC (average precision) | 0.646 [0.488, 0.801] (rule baseline 0.291, logistic 0.386) |
| precision@40 (2% budget) | 0.625 [0.450, 0.800] (rule baseline 0.325); paired difference +0.30 [+0.12, +0.48] |
| ROC-AUC | 0.957 |
| Brier / ECE, isotonic-calibrated | 0.0108 / 0.0073 (uncalibrated 0.0103 / 0.0041) |
| Cost threshold (chosen on the calibration block) | p ≥ 0.091 → 107 alerts, recall 0.79, precision 0.29 |

**By segment (product type, test block):**

| Type | n | Failures | PR-AUC | precision@k (k) | Brier | Recall at threshold |
|---|---:|---:|---:|---|---:|---:|
| L | 1,184 | 32 | 0.637 | 0.75 (24) | 0.0140 | 0.78 |
| M | 595 | 7 | 0.602 | 0.50 (12) | 0.0077 | 0.86 |
| H | 221 | 0 | n/a | n/a (4) | 0.0021 | n/a |

**By failure mode (evaluation only):** OSF 21/21 and PWF 10/10 flagged at the threshold, against TWF
4/10 and failures with no mode flag 0/2. The test block has no HDF or RNF failures. Tool-wear failures
happen at a random wear level between 200 and 240 min, so they are partly unpredictable by design.

| RUL regressor (official test, 100 engines) | Value |
|---|---|
| RMSE vs RUL_FD001 | 16.3 [13.9, 19.2] cycles (mean-life baseline 36.8, ridge 19.3) |
| PHM08 score | 407 (baseline 23,170) |
| Mean error | −0.43 cycles (slightly early on average, which PHM08 penalises less) |
| Event level, 20 validation engines | recall with lead ≥ 10 cycles = 1.00; median lead 29.5; 0 early false alarms |

## Calibration
Reliability diagrams, with Wilson intervals and cumulative expected-vs-observed failures, are in the
report. Isotonic recalibration on the calibration block did **not** improve the test block, because the
base rate shifts from 2.25% to 1.95%. Live calibration (ECE on reconciled labels) is a monitored signal
with a rollback threshold of 0.05.

## Limitations and risks
* AI4I labels are a near-deterministic function of the inputs, which flatters every model. Expect much
  lower performance on real equipment.
* The test sets are small, and the intervals are wide.
* The ranker is point-in-time: in the stream the median inspection lead is 0 steps. It does not give
  advance warning; the RUL model does.
* The H product type has too few failures to evaluate.
* Drift in the inputs (simulated torque +6 Nm, PSI 0.35) left calibration intact here. That cannot be
  assumed in general, so it triggers `retrain_review`.

## Ethical, fairness and privacy notes
No personal data is involved. "Fairness" here means equal service across asset segments: product types
receive different precision, and H cannot be assessed, so per-segment monitoring is part of the
runbook. Over-reliance is a risk. A ranked queue can crowd out inspections that engineers would do for
other reasons, so the rules stay as a guard-rail and the final call stays with the human planner.
