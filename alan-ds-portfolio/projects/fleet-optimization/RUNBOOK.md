# Runbook: fleet optimisation service

## Schedule
Daily, after the zone demand forecast (P50/P90) is published and before the vehicle booking cut-off
(example cron: `30 15 * * *`):

```bash
fleet-opt plan --vehicles inputs/vehicle_types.csv --zones inputs/zones_<date>.csv > plans/<date>.json
```

Weekly, the full study with frontier, sensitivity and the routing benchmark:

```bash
python scripts/download_data.py            # once; Solomon files, sha256-checked
fleet-opt run --vehicles ... --zones ... --data data/raw/solomon --out artifacts/runs
```

Exit codes are the contract: 0 = recommendation produced, 2 = data contract violation, 3 = infeasible input
refused (reasons in the JSON), anything else = bug.

## Approval
The output is a recommendation. A planner reviews `status`, `notes`, `constraint_slack` and `assumptions` and
approves before vehicles are booked or dispatched. Nothing in this system books or dispatches.

## What to monitor

| Signal | Where | Threshold / action |
|---|---|---|
| Exit code | scheduler | non-zero: page the owner; 3 means "fix inputs", not "retry" |
| `status` | plan JSON | `FALLBACK_HEURISTIC`: critical, review manually; `FEASIBLE_TIMEOUT`: warn, check `solver.gap` |
| `solver.gap` | plan JSON | > `decision.max_gap_for_recommendation` (2%): treat plan as a draft |
| `solver.runtime_s` | plan JSON | > 50% of `time_limit_s` on 3 consecutive days: raise limit or shrink scenarios |
| Service level | `objective_breakdown.service_level` | < `decision.target_service_level` (98%): review penalty / frontier |
| Utilisation | `objective_breakdown.utilization` | > 95%: no slack for surprises |
| Cleaning log | `cleaning_log` | any non-zero row: confirm the upstream table; never silently accept repeats |
| Forecast drift | `monitoring.demand_input_drift` vs previous day | any zone P50 moves > 20%: confirm with forecasting |
| Forecast calibration | realised demand vs P90 (weekly) | P90 exceeded on > 15% of zone-days: forecasts too narrow |
| Stress service | results.json `stress` | charger-downtime or breakdown service < target - 5 pts: review reserves |

## Failure modes

| Symptom | Likely cause | Response |
|---|---|---|
| Exit 2 "missing required columns" | upstream schema change | fix the export; do not hand-edit |
| Exit 3 "zone ... cannot be served" | coordinates wrong, window too short, all vehicle types out of range | check the zone row; the cleaning log shows swapped windows |
| Exit 3 "hard demand ... exceeds" | `demand_mode: hard` with forecast above fleet capacity | switch to penalty mode or add capacity; never relax silently |
| `FEASIBLE_TIMEOUT` every day | larger network, more scenarios | raise `solver.time_limit_s`, reduce `n_in_sample`, or use the HiGHS adapter |
| `FALLBACK_HEURISTIC` | solver failed or its plan failed validation | use the flagged greedy plan only after review; file a bug with the input hash |
| Plan swings day to day | P50 noise near a vehicle boundary | compare with the previous plan; consider a change penalty (not implemented) |

## Rollback
Runs are immutable and keyed by `run_id` (hash of inputs, config and version). To roll back, point `LATEST`
at the previous run (`echo <run_id> > artifacts/runs/LATEST`); the API serves whatever `LATEST` names. For a
bad release, pin the previous package version; configs are versioned with the code.

## Release checklist
1. `pytest` green, including the LP/B&B correctness tests and `test_timeout_is_never_presented_as_optimal`.
2. CI (with scipy) green: `test_matches_scipy_linprog`, `test_matches_scipy_milp_on_fleet_model`.
3. `fleet-opt demo` on the reference inputs: status `OPTIMAL`, Benders = extensive form on the cross-check,
   toy brute-force match, routing gaps not worse than the previous release.
4. Any config change reviewed: it changes every future `run_id` and usually the plan.
