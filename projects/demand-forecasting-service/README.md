# Demand forecasting service: daily node demand and cost-aware staffing

**Decision this supports:** how many labour hours (and people) to schedule per fulfilment node per day for
the next 28 days, when being short-staffed costs more than being over-staffed. The service forecasts daily
demand per node as a calibrated distribution, picks the staffing quantile from the configured cost ratio
(newsvendor), converts it to hours and headcount, and publishes a versioned, read-only plan. A planner
approves it.

> Data is synthetic (an M5-schema generator with known, planted issues) or public (M5, after you download it
> from Kaggle). Nothing here is company data. Costs are illustrative config values; savings are simulated.

## Results

<!-- RESULTS:START -->
Sample run `941c4464c205` (`demand-forecast demo`, synthetic M5-schema snapshot, seed 11: 192 series = 6 stores x 32
items, 1,100 sales days; rolling-origin backtest with 8 origins x 28 days, the last 5 origins evaluated =
700 store-days, 2015-08-18 to 2015-12-08). All numbers are copied from
[`artifacts/sample_run/941c4464c205/results.json`](artifacts/sample_run/941c4464c205/results.json); open
[`report.html`](artifacts/sample_run/941c4464c205/report.html) for the charts.

**Release gate:** the seasonal AR / dynamic regression model is released. It beats seasonal naive at the store
level on MASE (-21.0%) and scaled pinball (-22.6%). All three candidates pass the 2% gate; the champion is the
passing model with the lowest pinball. The GBM has the best point accuracy (MASE 0.734), but its quantiles are
slightly worse (pinball 0.258).

| Model (store level, MinT-shrink) | MASE | WAPE | Bias | Scaled pinball | P10-P90 coverage | P90 hit rate |
|---|---:|---:|---:|---:|---:|---:|
| **Seasonal AR / dynamic regression (champion)** | **0.743** | **14.8%** | +2.8% | **0.252** | 81.7% | 90.3% |
| Global GBM (hist trees) | 0.734 | 14.7% | -3.8% | 0.258 | 81.9% | 90.7% |
| ETS damped Holt-Winters | 0.770 | 15.5% | -0.5% | 0.275 | 79.9% | 86.6% |
| Seasonal naive (baseline) | 0.940 | 19.1% | -1.1% | 0.325 | 80.6% | 90.1% |

**Calibration and segments (champion):**
* The P10-P90 band covers 81.7% of store-days against a nominal 80%, and the P90 covers 90.3% against a nominal 90%.
* On calendar peak days (holidays and the pre-Christmas season, 210 store-days) coverage drops to 71.4%, against
  86.1% on other days, and MASE rises to 0.846 from 0.699. The bands are too narrow exactly when demand is
  highest.
* MASE by horizon week is 0.649, 0.856, 0.750 and 0.718 for weeks 1 to 4. For seasonal naive it is 0.862, 1.055,
  0.948 and 0.896.
* By store, WAPE runs from 13.5% (CA_2) to 17.9% (TX_1, the store with the planted unexpected peak). Bias is
  positive at every store (+0.6% to +4.9%), so the champion slightly over-forecasts.

**Hierarchy:**
* Base forecasts are incoherent: the largest gap between a parent and the sum of its children is 12.7 units.
* After reconciliation the gap is below 1e-12 for every method.
* MinT-shrink changes store-level MASE only a little: 0.7436 base vs 0.7431 reconciled for the champion,
  and 0.7443 vs 0.7342 for the GBM.

**Staffing (simulated, illustrative costs of 75 per short hour and 25 per idle hour, so the critical ratio is
0.75):**

| Policy | Mean cost per store-day | Difference vs seasonal-naive point | 95% CI (paired block bootstrap) |
|---|---:|---:|---:|
| Seasonal naive point forecast | 117.9 | - | - |
| Champion P50 | 91.0 | -26.9 | -36.2 to -17.8 |
| **Champion P75 (cost-optimal quantile)** | **76.8** | **-41.1** | **-52.1 to -29.8** |
| Seasonal naive at its P75 | 96.7 | -21.2 | -28.7 to -14.2 |

The empirical cost curve is flat between tau 0.65 and 0.75: its minimum on the grid is at tau 0.70 (76.4), next
to the theoretical 0.75. These are simulated costs on synthetic backtest actuals, not realised savings.

**Failure cases:**
* Unexpected peak: the residual rule flags 5 TX_1 store-days. Champion WAPE on them is 53.8%, against 14.3% on
  other days.
* Cold start: WI_2 had 18 days of history at the last origin. The hierarchy-share fallback scores a WAPE of
  23.6%, against 28.4% for seasonal naive and 32.4% for ETS on its own history.

**Operations:**
* The registry round trip reproduces the in-memory forecast exactly.
* Monitoring raised 1 alert, input drift on the price index (PSI 0.70), within the alert budget of 5.
* Freshness is OK (0 days stale).
* The champion beat the baseline on all 5 evaluated origins.

**Cleaning log (sample run):**

| Rule | Count | Planted (truth.json) |
|---|---:|---:|
| duplicate_item_days | 3,294 | 3 duplicate series rows |
| calendar_gap_cells | 300 | 2 dropped day columns |
| negative_sales_cells | 20 | 20 |
| missing_sales_cells | 40 | 40 |
| prelaunch_cells (structural zeros) | 40,193 | - |
| post_discontinuation_cells | 0 | 0 discontinued series in this seed |
| price_gap_cells | 70 | 10 weeks x 7 days |
| stockout_proxy_cells | 24 | 4 runs (10-13 days), all 4 flagged; causal rule flags from the 7th zero day |
| item_gross_error_cells | 2 | 2 |
| intermittent_series | 66 | - |
| node_unexplained_surge_cells | 42 | 1 store-wide peak |
| cold_start_stores | 1 | WI_2 |

**What this means for the decision:** on this synthetic network, staffing to the cost-implied quantile of a
calibrated forecast lowers simulated cost compared with staffing to last week's volume. Most of the gain comes
from the better forecast: moving seasonal naive itself to P75 saves 21.2, while the champion at P75 saves 41.1.
Calendar peaks remain under-covered, so peak days need a wider buffer or a flex pool, not a narrower plan.
<!-- RESULTS:END -->

## Data

* **Synthetic snapshot (default).** `simulate.py` writes the three M5 files (`sales_train_evaluation.csv` wide
  `d_1..d_N`, `calendar.csv` with weekday/events/SNAP, `sell_prices.csv` weekly) for a state > store >
  category > department > item hierarchy. Demand has weekly and yearly seasonality, trend, holiday peaks and a
  pre-Christmas season, SNAP effects, price elasticity with regular-price steps and promotions, intermittent
  low-volume items, launches (no price before launch = structural zeros), discontinuations, stockouts, one
  unexpected store-wide peak and one cold-start store. `truth.json` lists every planted issue.
* **Real M5.** `demand-forecast run --data data/raw/m5` after downloading from
  [Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (see `data/README.md`;
  `scripts/download_data.py` unpacks and checksums the files). The same loader is tested on a hand-made fixture
  in exact M5 format (`tests/fixtures/m5_tiny/`).
* **Warehouse-day aggregate.** `warehouse_day.csv` in every run: units, labour hours needed, promo share and
  active items per store-day.

## Cleaning (explicit, counted, causal)

| Rule | Treatment |
|---|---|
| Duplicate item-days | dropped, first kept |
| Calendar gaps (missing day columns / calendar rows) | filled explicitly as missing, then imputed |
| Negative sales | missing (demand cannot be negative), then imputed |
| Missing cells | mean of the same weekday in the previous 4 weeks (causal), fallback trailing mean |
| Before the first price week | **not demand** (structural zero) |
| After the last price week | discontinued: not demand |
| Price gaps inside an item's life | forward-filled, flagged |
| Stockout proxy | >= 7 consecutive zeros of an item selling >= 2/day: flagged; training value = pre-run rate |
| Gross errors (item) | capped in the training series at trailing median + 10 x scale; events, season, promos exempt |
| Unexplained surges (bottom node) | capped in the training series at trailing median + 4 x scale; events and season exempt |
| Cold-start stores | kept out of the hierarchy, forecast by hierarchy share |

Evaluation always uses the cleaned *actuals*, never the capped training series. Every rule uses only the past
(plus the known price and event calendars); a test checks that cleaning a truncated history gives identical
values.

## Methods

| Model | What it is |
|---|---|
| Seasonal naive | last week's same weekday; baseline, fallback and MASE scale |
| ETS | damped additive Holt-Winters; alpha/beta/gamma/phi by Nelder-Mead on SSE (numpy/Python, implemented here) |
| Seasonal AR / dynamic regression | trend + weekly/yearly Fourier + events + SNAP + price terms, AR(7) errors (ARIMA-family stand-in) |
| Global GBM | histogram regression trees in numpy, one model across nodes; lags >= horizon, calendar, planned price/promo |

* **Probabilistic:** split-conformal P10/P50/P80/P90 (and the cost-optimal quantile) from backtest residuals per
  level and horizon week, calibrated only on earlier origins; monotone and non-negative.
* **Hierarchy:** total > state > store > store x category; bottom-up, OLS, WLS and MinT-shrink reconciliation
  (coherence tested).
* **Backtest:** rolling origin, 8 origins x 28 days, first 3 origins only calibrate; WAPE, MASE, bias, scaled
  pinball, P10-P90 coverage and P90 hit rate by model, level, horizon, node and peak vs non-peak.
* **Release gate:** a model must beat seasonal naive on MASE and pinball (by 2%) at the store level, else
  production falls back to seasonal naive (tested).
* **Capacity:** critical ratio c_u / (c_u + c_o) -> quantile -> hours -> headcount; simulated operating cost of
  P50 staffing vs the cost-optimal quantile vs seasonal naive, with paired block-bootstrap intervals.
* Optional cross-checks against statsmodels (ETS, SARIMAX), scikit-learn (HistGradientBoosting), LightGBM and
  Prophet run in CI via `pytest.importorskip`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                   # unit, leakage, integration and cross-check tests
demand-forecast demo                     # synthetic snapshot -> full job -> artifacts/runs/<run_id>/
demand-forecast snapshot --out data/snapshots/synthetic   # write the synthetic M5 files only
demand-forecast validate --data data/snapshots/synthetic  # contract + cleaning log (exit 2 on violation)
demand-forecast run --data data/raw/m5 --out artifacts/runs   # real M5 (download first)
```

Docker and API:

```bash
docker build -t demand-forecast .
docker run --rm -v "$PWD/artifacts:/app/artifacts" demand-forecast                     # demo run
docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts" \
  --entrypoint uvicorn demand-forecast app.api:app --host 0.0.0.0 --port 8000           # read-only API
# GET /runs, /runs/latest, /runs/{id}/forecasts?node=CA_1&horizon=7, /runs/{id}/capacity, /runs/{id}/report
```

## Pipeline

```
snapshot (M5 files) -> data contract (exit 2) -> long table -> cleaning log -> node panel + hierarchy
  -> rolling-origin backtest (4 models x 5 reconciliations) -> conformal quantiles -> release gate
  -> registry (npz + json, content-hashed version) -> reload -> batch forecast -> reconcile -> quantiles
  -> capacity plan (critical-ratio quantile -> hours -> headcount) -> monitoring (freshness, PSI, accuracy)
  -> artifacts/runs/<run_id>/{results.json, report.html, report.md, forecasts.csv,
                              capacity_recommendations.csv, cleaning_log.csv, metrics_*.csv, *.png, registry/}
```

Persisted forecast rows: `node, level, forecast_origin, target_date, horizon, model_version, cold_start, yhat,
q10, q50, q80, q90, q75`. `run_id = sha256(data + config + version)[:12]`.

## Validation gates

| Gate | Fails when | Effect |
|---|---|---|
| Data contract | missing columns, days not in the calendar, duplicate calendar dates, non-positive prices, inconsistent hierarchy ids, infinite sales | exit 2, nothing published |
| Leakage guard | a lag shorter than the horizon in config; a feature row needing a day after the origin | config error / `LeakageError` |
| Release gate | candidate not better than seasonal naive on MASE and pinball by 2% | seasonal naive released |
| Registry round trip | reloaded model does not reproduce the in-memory forecast | recorded in `results.json` |
| Monitoring | stale snapshot, PSI >= 0.25, champion worse than baseline on an origin | alert (budget 5 per run) |

## Repository layout

```
configs/        default.yaml (strict, validated)
src/            demand_forecast: simulate, m5io, contracts, cleaning, hierarchy, features, models, gbm,
                forecasters, backtest, probabilistic, evaluation, capacity, registry, monitoring, failure,
                pipeline, report, cli
tests/          config, data/loader, cleaning, hierarchy, models (+ optional cross-checks), leakage,
                probabilistic/metrics, decision, registry/monitoring, pipeline, API
app/            read-only FastAPI over finished runs
reports/        technical_design.md, model_card.md, business_memo.md
artifacts/      sample_run/<run_id>/ committed example outputs
RUNBOOK.md      schedule, monitoring thresholds, failure modes, rollback, release checklist
```

## Limitations

* The generator has a known structure; real demand has weather, competitor and substitution effects that are
  not simulated. Results show the method and its controls, not real-world accuracy.
* The GBM uses only lags >= 28 days (direct strategy), which is leakage-safe but weaker at short horizons.
* ETS has weekly seasonality only; yearly effects come from the dynamic regression and GBM.
* Conformal bands assume recent errors resemble future errors; after a structural break they are too narrow
  until new residuals arrive.
* Simulated cost uses continuous hours; headcount rounding is shown in the plan but not costed.
* Quantiles are per node and are not coherent across the hierarchy.

## References

Hyndman & Athanasopoulos, [*Forecasting: Principles and Practice*](https://otexts.com/fpp3/) (ETS, dynamic
regression, hierarchical reconciliation); Wickramasuriya, Athanasopoulos & Hyndman (2019), *Optimal
forecast reconciliation for hierarchical and grouped time series through trace minimization* (MinT);
Schafer & Strimmer (2005), shrinkage covariance; Makridakis, Spiliotis & Assimakopoulos (2022), *M5 accuracy
competition: results, findings and conclusions*; Angelopoulos & Bates (2021), *A gentle introduction to
conformal prediction* ([arXiv:2107.07511](https://arxiv.org/abs/2107.07511)); Ke et al. (2017), *LightGBM*.

---

Built by Alan Varkey · [Portfolio](https://alanvark.github.io/ds-portfolio/) · [LinkedIn](https://www.linkedin.com/in/alanvarkey1) · [GitHub](https://github.com/AlanVark). One of eight projects in [ds-portfolio](https://github.com/AlanVark/ds-portfolio).
