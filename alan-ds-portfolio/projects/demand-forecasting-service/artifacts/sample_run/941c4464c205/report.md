# Demand forecast report - run `941c4464c205`

**Release gate:** Seasonal AR / dynamic regression - dynreg beats seasonal_naive on MASE (-21.0%) and pinball (-22.6%).

Staffing each store-day to the P75 demand quantile of the champion cost 77 per store-day in the simulation, vs 118 for seasonal-naive point staffing (difference -41, 95% CI -52 to -30) and 91 for P50 staffing. Costs are SIMULATED with illustrative rates (75/hour short, 25/idle hour).

## Accuracy (store level, evaluated origins 2015-08-18 to 2015-12-08)

| Model | MASE | WAPE | Bias | Scaled pinball | P10-P90 coverage | P90 hit rate |
|---|---:|---:|---:|---:|---:|---:|
| Seasonal AR / dynamic regression | 0.743 | 14.8% | 2.8% | 0.252 | 81.7% | 90.3% |
| ETS damped Holt-Winters | 0.770 | 15.5% | -0.5% | 0.275 | 79.9% | 86.6% |
| Global GBM (hist trees) | 0.734 | 14.7% | -3.8% | 0.258 | 81.9% | 90.7% |
| Seasonal naive (baseline) | 0.940 | 19.1% | -1.1% | 0.325 | 80.6% | 90.1% |

![Backtest](backtest.png)

![MASE by horizon](horizon.png)

## Capacity

Critical ratio 0.75; simulated mean cost per store-day by policy:

| Policy | Mean cost | Diff vs SN | CI low | CI high |
|---|---:|---:|---:|---:|
| seasonal_naive_point | 118 | 0 | 0 | 0 |
| champion_p50 | 91 | -27 | -36 | -18 |
| champion_cost_optimal | 77 | -41 | -52 | -30 |
| seasonal_naive_cost_optimal | 97 | -21 | -29 | -14 |

![Cost curve](cost.png)

## Cleaning log

| Rule | Count | Action |
|---|---:|---|
| calendar_rows_filled | 0 | missing calendar dates inserted (no events, SNAP=0) |
| duplicate_item_days | 3,294 | dropped (first record kept) |
| calendar_gap_cells | 300 | 2 dates absent from the sales file; filled as missing then imputed |
| negative_sales_cells | 20 | set to missing then imputed (demand cannot be negative) |
| missing_sales_cells | 40 | imputed: mean of same weekday, previous weeks |
| prelaunch_cells | 40,193 | excluded from demand (40109 recorded zeros before the first price week are not demand) |
| post_discontinuation_cells | 0 | excluded from demand (0 series discontinued: no price after their last week) |
| price_gap_cells | 70 | forward-filled from the previous week and flagged |
| stockout_proxy_cells | 24 | flagged (>= 7 consecutive zeros of a >= 2.0/day item); training value = pre-run rate |
| item_gross_error_cells | 2 | capped in the training series at trailing median + 10 x scale (events, holiday season and promotions exempt) |
| intermittent_series | 66 | kept; > 50% zero days while on sale (true zeros, not missing) |
| node_unexplained_surge_cells | 42 | bottom-node training value capped at trailing median + 4 x scale (events and holiday season exempt) |
| cold_start_stores | 1 | excluded from the hierarchy (< 56 days history at first origin); hierarchy-share fallback: WI_2 |

## Failure cases

- Unexpected peak: 5 store-days flagged; WAPE 53.8% on them vs 14.3% elsewhere.
- Cold start WI_2 at 2015-12-08 (18 days): seasonal_naive_own_history WAPE 28.4%
- Cold start WI_2 at 2015-12-08 (18 days): hierarchy_share_fallback WAPE 23.6%
- Cold start WI_2 at 2015-12-08 (18 days): ets_own_history WAPE 32.4%

Synthetic data; simulated costs; not real-world impact.