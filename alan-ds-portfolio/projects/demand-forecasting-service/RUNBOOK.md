# RUNBOOK - demand forecasting service

Batch job that turns a daily M5-format snapshot into a 28-day node forecast (P10/P50/P80/P90 + the
cost-optimal quantile) and a staffing recommendation per store-day. Read-only API on top. No step writes to
an operational system: a planner approves the staffing plan.

## Schedule

| When | What | Command |
|---|---|---|
| Daily 05:00 local, after the sales snapshot lands | contract + cleaning check | `demand-forecast validate --data <snapshot>` |
| Daily, if validate exits 0 | full job (backtest, gate, registry, forecast, capacity) | `demand-forecast run --data <snapshot> --out artifacts/runs` |
| Weekly (Monday) | review report, gate table, alerts; sign off the staffing plan | open `artifacts/runs/LATEST` report |
| Quarterly | review cost rates (`capacity.cost_under_per_hour`, `cost_over_per_hour`) with finance/ops | config PR |

Exit codes: `0` ok, `2` data-contract violation (nothing is published), anything else = code error (page
the owner).

## Monitoring signals and thresholds

| Signal | Where | Threshold | Action |
|---|---|---|---|
| Freshness | `monitoring.freshness` | > `max_staleness_days` (2) | Do not publish; the previous run stays LATEST. Chase the upstream snapshot. |
| Input drift (PSI) | `monitoring.input_drift` | warn >= 0.10, alert >= 0.25 | Check for assortment, price-file or calendar changes; compare cleaning counts to last run. |
| Rolling accuracy vs gate | `monitoring.rolling_accuracy` | champion MASE > seasonal-naive MASE on an origin | Investigate; two consecutive alerts -> pin the baseline (see rollback). |
| Release gate | `gate` | candidate must beat seasonal naive on MASE and pinball by 2% | Automatic: if nothing passes, production uses seasonal naive (`fallback: true`). |
| Interval coverage | report, `coverage_80` | outside 70-90% for P10-P90 | Re-check calibration window; a structural break makes old residuals stale. |
| Cleaning counts | `cleaning_log` | any rule count x3 vs the last run | Upstream data problem until proven otherwise. |
| Alert budget | `monitoring.alerts` | max 5 per run; the rest counted in `suppressed` | Fix the top alert first. |

## Failure modes

| Failure | Symptom | Response |
|---|---|---|
| Snapshot late / partial | freshness alert, gap-day count jumps | Hold; re-run when complete. Never forecast from a partial day. |
| Schema change | exit 2, `missing required columns` / `not in calendar` | Fix the extract or the contract; never relax the contract to get a green run. |
| Unexpected peak (no calendar event) | store-days > 1.25 x P90, rolling-accuracy alert | Live day: staff to P90 and call the flex pool; afterwards the node surge rule caps those days in training so the next origin does not learn a fake level. Add the event to the calendar if it will recur. |
| New node (cold start) | store in `panel.cold_start_stores` | Forecast = share of state demand x state forecast (`+hierarchy_share` version suffix). Joins the hierarchy once it has `min_history_days` at the first backtest origin. Review weekly; widen staffing to P90 for its first 4 weeks. |
| Stockout spell | `stockout_proxy_cells` rises | Censored demand is imputed for training only; check replenishment with the store. |
| Price file gap | `price_gap_cells` rises | Forward-filled and flagged; fix upstream before the next promotion week. |
| Model registry unreadable | `load_model` error | Re-run the job; registry files are content-addressed and immutable. |

## Rollback

* Every run is immutable under `artifacts/runs/<run_id>/`; `LATEST` is a pointer. Roll back by writing the
  previous `run_id` into `LATEST` (the API serves whatever LATEST points to).
* Pin the baseline: raise `gate.min_improvement` to `0.99` so every candidate fails the gate and production
  releases seasonal naive (the backtest still runs, so you keep seeing whether a candidate recovers).
* Model files are `<model>-<hash>.npz/.json`; `CHAMPION` names the released version. No pickle is ever loaded.

## Release checklist (code or config change)

1. `pytest` green (unit, leakage, integration; optional cross-checks run in CI with the `dev` extra).
2. `ruff check .` and `bandit -q -r src app` clean.
3. `demand-forecast demo` on the default config: gate result, coverage and simulated cost table reviewed
   against the previous sample run; differences explained in the PR.
4. Leakage tests unchanged or strengthened (`tests/test_leakage.py`).
5. Cost-rate changes signed off by the operations owner (they move the staffing quantile).
6. Update `reports/model_card.md` if metrics by segment change materially.
