# Technical design

## Problem framing

* **Decision.** How many labour hours (and people) to schedule per node per day for the next 28 days, when a
  short hour (overtime, agency premium, backlog) costs more than an idle hour.
* **Target.** Daily unit demand per node. "Node" = store in the M5 hierarchy (the staffing unit); the
  hierarchy total > state > store > store x category is forecast too, because planners also staff regional
  pools and because category series are more stable to learn from.
* **Loss.** Newsvendor: cost = c_u * hours short + c_o * idle hours. The optimal plan staffs to the
  tau* = c_u / (c_u + c_o) quantile of demand (0.75 with the default illustrative 75/25 rates). So the
  forecast must be a calibrated *distribution*, not only a mean; accuracy is judged with pinball loss as well
  as MASE/WAPE.

## Assumptions (stated, not proven)

1. The weekly price file and the event calendar are known in advance (true in M5: both extend 28 days past
   the last sales day). Prices and assortment at the target date are therefore legitimate features.
2. A day with no price row means "not on sale": structural zero, not demand.
3. Demand is observed as sales: stockouts censor it; the stockout proxy only partially repairs this.
4. The relationship units -> labour hours is linear (`units_per_hour`). Real sites have setup time, mix and
   learning effects.
5. Residuals from recent backtest origins are exchangeable with the next forecast's errors (needed for
   conformal coverage). A structural break violates this; the coverage monitor is the check.

## Data handling

`m5io.m5_to_long` melts the wide file with numpy (no `pd.melt` copy), maps `d_n` to dates through the
calendar and joins weekly prices. `cleaning.clean_m5` then works on series x day matrices, one rule at a time,
each counted in the cleaning log. Every rule is causal (only past values, plus the known price/event
calendars), which `test_cleaning_is_causal_truncation_invariant` checks: cleaning the first T days alone equals
cleaning the whole history for those days. Outlier capping and stockout imputation change only the *training*
series; evaluation uses the cleaned actuals, so the backtest is not flattered by capping.

## Methods and why

| Method | Role | Notes |
|---|---|---|
| Seasonal naive (lag 7) | Baseline and fallback | What a planner does with last week's sheet. Also the MASE scale. |
| ETS damped additive Holt-Winters | Local statistical model | Error-correction recursions in pure Python; alpha, beta, gamma, phi fitted by Nelder-Mead (implemented here) on one-step SSE, inside an admissible box via logistic transforms. Weekly season only. |
| Seasonal AR / dynamic regression | ARIMA-family stand-in | OLS (small ridge) on trend + weekly & yearly Fourier + event dummies + season ramp + SNAP + log price index + promo share, then AR(7) on the residuals, forecast recursively. Honest label: regression with AR errors, not a full SARIMA. |
| Global GBM | Cross-node learner | Histogram regression trees (squared loss) in numpy, one model across all nodes on scale-free targets. Direct strategy with lags >= horizon (28, 35, 42, 49, rolling means ending at t-28, lag 364), plus calendar, planned price, promo share and assortment ratio. |

**Leakage controls.** The config rejects any lag shorter than the horizon. `features.gbm_features` receives
only `y_train[:, :origin + 1]` and raises `LeakageError` if a row would need a later day. Tests replace every
value after the origin with noise and require identical forecasts from all four models.

**Probabilistic forecasts.** Split-conformal quantiles of scaled residuals (y - yhat) / level, per
(hierarchy level, horizon week), with the finite-sample order statistic. Calibration is *expanding*: origin k
uses only residuals from origins < k whose targets were observed by origin k. Quantiles are sorted
(monotone) and clipped at zero.

**Hierarchy.** Base forecasts for every node; bottom-up, OLS, WLS-structural and MinT-shrink (Schafer-Strimmer
shrinkage of the residual covariance from earlier origins) reconciliation. Reconciled bottom forecasts are
clipped at zero and summed, so every level is coherent and non-negative. Quantiles are per node and are not
reconciled (quantiles do not add).

**Release gate.** At the store level (the decision level) a candidate must beat seasonal naive on MASE *and*
scaled pinball by at least 2%. Among those that pass, the lowest pinball wins; if none passes, production
releases seasonal naive. The gate result is in every `results.json`.

**Capacity decision.** Hours = quantile(tau*) / units_per_hour; headcount = ceil(hours / shift). The backtest
simulates the cost of four policies on actual demand: seasonal-naive point staffing (the status quo), champion
P50, champion at tau*, seasonal naive at tau*. Paired block bootstrap (blocks = origin x store) gives 95%
intervals for the cost differences. These are simulated with illustrative rates, never realised savings.

## Alternatives considered and rejected

* **Full SARIMA via statsmodels in core.** Not installable in the build sandbox and slow per node; kept as an
  optional CI cross-check (`SARIMAX`) instead.
* **Recursive multi-step GBM.** Uses lag-1 features but compounds errors and makes leakage harder to audit; the
  direct "lag >= horizon" design is simpler to prove leakage-free. Cost: weaker short-horizon accuracy.
* **Quantile GBM per tau.** Four extra models per origin and quantile crossing; conformal residual quantiles
  give calibrated bands for any model with one mechanism, including the baseline.
* **Item-level forecasting.** M5 scoring is item level, but staffing needs node totals. Item-level models
  would be dominated by intermittency; cleaning is done at item level (where launches and stockouts live),
  forecasting at store x category and above.
* **Prophet.** Heavy dependency (cmdstan). Optional cross-check only.

## Production shape

CLI (`snapshot`, `validate`, `run`, `demo`) -> contract (exit 2) -> cleaning log -> panel -> rolling backtest
-> gate -> registry (`npz` + `json`, content-hashed version, `CHAMPION` pointer, loaded with
`allow_pickle=False`) -> batch forecast from the *reloaded* model (round-trip checked) -> capacity plan ->
monitoring -> immutable `artifacts/runs/<run_id>/` + `LATEST`. `run_id = sha256(data + config + version)[:12]`.
Persisted forecast rows carry `forecast_origin, target_date, horizon, model_version` and the quantiles.
