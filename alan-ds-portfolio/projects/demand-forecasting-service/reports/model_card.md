# Model card - daily node demand forecaster

## Intended use

* Forecast daily unit demand per fulfilment node (store) and its hierarchy for the next 1-28 days, as
  quantiles, to size labour hours and headcount under asymmetric costs.
* Users: workforce/production planners. Output is a recommendation reviewed by a person; the service never
  writes to a scheduling system.
* Out of scope: item-level replenishment, price optimisation, individual-level decisions of any kind, nodes
  with less than one week of history (they get the hierarchy-share fallback instead).

## Data

* Training/evaluation data in this repository: a synthetic M5-schema snapshot (`simulate.py`, seed 11), 5 stores
  x 32 items over 1,100 days plus one cold-start store. No personal data; no company data.
* Real data option: Kaggle M5 (Walmart unit sales, 2011-2016), subject to the competition rules; not used for
  any number reported here.
* Cleaning: see the cleaning log in each run (`cleaning_log.csv`); structural zeros before launch / after
  discontinuation are excluded from demand, stockouts and outliers are repaired in the training series only.

## Models

Champion selection is automatic at the release gate (store level, beat seasonal naive on MASE *and* scaled
pinball by 2%, else fall back to seasonal naive). Candidates: ETS damped Holt-Winters, seasonal AR / dynamic
regression, global histogram GBM. Quantiles: split-conformal on scaled backtest residuals by level and horizon
week; reconciliation: MinT-shrink.

## Metrics

<!-- METRICS:START -->
From sample run `941c4464c205` (`artifacts/sample_run/941c4464c205/results.json`). The data is synthetic (seed 11). The
backtest has 5 evaluated origins x 28 days x 5 stores = 700 store-days. Calibration uses only the earlier
origins.

**Gate decision:** the champion is `dynreg` (seasonal AR / dynamic regression), released as model version
`dynreg-3ca487931c7e`. It improves on seasonal naive by -21.0% MASE and -22.6% scaled pinball at the store
level. There is no fallback.

| Model (store level) | MASE | WAPE | Bias | Scaled pinball | P10-P90 coverage (80% nominal) | P90 hit (90% nominal) |
|---|---:|---:|---:|---:|---:|---:|
| dynreg (champion) | 0.743 | 14.8% | +2.8% | 0.252 | 81.7% | 90.3% |
| gbm | 0.734 | 14.7% | -3.8% | 0.258 | 81.9% | 90.7% |
| ets | 0.770 | 15.5% | -0.5% | 0.275 | 79.9% | 86.6% |
| seasonal_naive | 0.940 | 19.1% | -1.1% | 0.325 | 80.6% | 90.1% |

| Champion by level | MASE | WAPE | P10-P90 coverage | P90 hit |
|---|---:|---:|---:|---:|
| total | 0.764 | 7.9% | 82.1% | 90.7% |
| state | 0.719 | 11.5% | 84.3% | 91.7% |
| store | 0.743 | 14.8% | 81.7% | 90.3% |
| store x category | 0.737 | 23.7% | 80.4% | 90.8% |

| Champion segment | MASE | WAPE | P10-P90 coverage | P90 hit |
|---|---:|---:|---:|---:|
| Non-peak days (490 store-days) | 0.699 | 14.2% | 86.1% | 92.4% |
| Calendar peak days (210 store-days) | 0.846 | 16.2% | 71.4% | 85.2% |

**By horizon week** (champion MASE): 0.649, 0.856, 0.750 and 0.718 for weeks 1 to 4. Seasonal naive scores
0.862, 1.055, 0.948 and 0.896.

**By node** (champion):

| Store | WAPE | Bias |
|---|---:|---:|
| CA_1 | 13.8% | +4.5% |
| CA_2 | 13.5% | +2.4% |
| TX_1 | 17.9% | +1.6% |
| TX_2 | 14.7% | +0.6% |
| WI_1 | 14.8% | +4.9% |

The bias is positive at every store, so the champion over-forecasts slightly everywhere.

**Failure segments:**
* Planted unexpected peak (TX_1): WAPE is 53.8% on the 5 flagged store-days, against 14.3% elsewhere.
* Cold-start store WI_2 (18 days of history): the hierarchy-share fallback scores a WAPE of 23.6%, against
  28.4% for seasonal naive and 32.4% for ETS on its own history.

**Calibration reading:** coverage is within the RUNBOOK band of 70-90% overall and on peak days. On peak days it
sits only 1.4 points above the lower trigger. In practice the bands are too narrow on holidays and in the
pre-Christmas season.
<!-- METRICS:END -->

## Calibration

Quantiles are calibrated on earlier origins only (expanding window). Coverage is reported per run; the RUNBOOK
treats P10-P90 coverage outside 70-90% as a recalibration trigger. Calibration is per node and per horizon
bucket pooled across nodes of the same level, so small or unusual nodes can be mis-calibrated even when the
pooled number looks right.

## Limitations

* Synthetic data with a known generator: accuracy here says nothing about accuracy on a real network.
* Holiday effects are learned from two previous years; a holiday that moves (Easter) or a new event is weak.
* The GBM sees sales only with a lag of at least 28 days (leakage-safe direct strategy).
* Unexpected peaks (weather, outages, viral demand) are not forecastable from these inputs; the service
  detects them afterwards and protects the next training window.
* Cold-start nodes assume the new node behaves like a scaled copy of its state.

## Ethical, fairness and privacy notes

* No personal data is used or produced. Forecasts are aggregate unit counts.
* Staffing recommendations affect people's shifts. The cost ratio that drives the quantile is a business
  choice: a high under-staffing cost pushes towards more scheduled hours (less overtime pressure), a high idle
  cost towards fewer. The ratio must be set and reviewed by accountable owners, not tuned silently.
* Systematic bias by node (for example persistent under-forecast in one region) would translate into
  persistent under-staffing there; per-node bias is reported in `metrics_by_node.csv` and should be reviewed.
* Simulated costs are illustrative and must not be presented as realised savings.
