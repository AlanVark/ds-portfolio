# Runbook: causal impact platform

## Schedule
Weekly batch after the station-week snapshot lands (example cron: `0 6 * * 1`):

```bash
causal-impact estimate --data s3://bucket/panels/station_week_<snapshot>.parquet --out artifacts/runs
```

For a local demo, replace the S3 path with a file path. Airflow or Prefect can wrap the same CLI call; the
exit code is the contract (0 = success, 2 = data contract violation, anything else = bug).

## What to monitor

| Signal | Where | Action threshold |
|---|---|---|
| Exit code | scheduler | any non-zero: page the owner |
| Rows dropped by cleaning | `results.json -> cleaning.share_dropped` and `cleaning.log` | > 1% overall, or any rule jumping 5x vs last run |
| Contract warnings | `results.json -> contract.warnings` | missing unit-periods > 5% |
| Dropped cells | `results.json -> dropped_cells` | any, under never_treated design |
| Gate status | `results.json -> diagnostics.gates` | any `false`: hold the decision |
| Propensity overlap | `results.json -> cross_section.overlap` | > 10% of adopters trimmed, or weighted-control ESS < 20 |
| Weighted balance | `results.json -> cross_section.balance[].smd_after` | any abs > 0.1 |
| DiD vs AIPW disagreement | `comparison_table` | AIPW outside the DiD 95% CI: investigate time-varying confounding |
| Effect drift | compare `overall.estimate` with the previous `LATEST` | moves outside the previous CI |
| Runtime | scheduler logs | > 5x the median of the last 8 runs |

## Failure modes

| Symptom | Likely cause | Response |
|---|---|---|
| `duplicate_station_week` count jumps | upstream join fanned out | cleaning keeps the first record and logs the count; fix the snapshot if the count is not ~0 |
| `impossible_labor_hours` count jumps | unit change (minutes logged as hours) or a time-clock outage | check the source; never raise `max_hours_per_unit` to make it pass |
| Exit 2, "duplicate" from `validate` on raw data | cleaning disabled in the config | re-enable cleaning or fix the snapshot |
| Exit 2, "constant within each unit" | treatment dates edited mid-rollout | confirm the true start date with the rollout owner |
| `HOLD_DESIGN_FAILED`, pretrend | treated stations were already diverging | do not report the ATT; investigate selection, consider a different comparison group |
| `HOLD_DESIGN_FAILED`, placebo | anticipation or a concurrent change | check for other launches in the window |
| Very wide CI | few never-treated stations | switch to `not_yet_treated` and document it |

## Rollback
Results are immutable and keyed by `run_id`. To roll back, point `LATEST` at the previous run ID
(`echo <run_id> > artifacts/runs/LATEST`). The API serves whatever `LATEST` names. Nothing in this system
executes a policy, so a bad run never changes operations by itself.

## Release checklist
1. `pytest` green, including the violated-trend and null-effect tests.
2. `causal-impact montecarlo --reps 200`: CI coverage within two Monte Carlo SEs of 95%.
3. `causal-impact hillstrom`: AIPW bias interval vs the experimental benchmark still covers zero for visit.
4. Config change reviewed: any change to gates, cleaning rules or thresholds changes every future `run_id`.
