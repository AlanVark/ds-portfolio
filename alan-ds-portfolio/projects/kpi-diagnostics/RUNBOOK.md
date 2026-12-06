# Runbook: KPI diagnostics

## Schedule
Weekly batch after the cost feed for the closed week has settled (example cron: `0 7 * * 2`, Tuesday 07:00
UTC, so night batches that close after midnight UTC and next-day restatements are in):

```bash
kpi-diagnostics run --data /mnt/feeds/cost_facts/<week> --out artifacts/runs \
  --snapshot "$(date -u +%Y-%m-%dT%H:00:00Z)"
```

Always pass an explicit `--snapshot`. The `snapshot_id` in `results.json` identifies exactly which record
versions were used; rerunning with the same snapshot reproduces every number. Airflow or Prefect can wrap
the same call. Exit codes are the contract: 0 ok, 2 data contract / grain / reconciliation failure, 3 synthetic
recovery gate failed (demo only), anything else is a bug.

## What to monitor

| Signal | Where | Action threshold |
|---|---|---|
| Exit code | scheduler | any non-zero: page the owner, do not publish |
| Excluded sites | `results.json -> data_quality.flags.excluded_sites` | any site: check the feed before reading the bridge (it changes mix) |
| Late rows | `flags.late_rows_excluded` | > 1% of rows: rerun with a later snapshot before acting |
| Missing segment-days | `flags.missing_segment_days_in_periods` | > 0.5% of segment-days |
| Zero-denominator segment-days | `flags.zero_denominator_segment_days` | rising week on week (closures or mapping errors) |
| Reconciliation | `sql_checks.reconciliation.passed` | false: the run already failed with exit 2 |
| Detector calibration | `anomalies.calibration.within_budget` | false: false-alert rate on clean synthetic data above 1% |
| Alert severity | `alert.json -> severity` | `high`: send to the cost review; `medium`: weekly digest |
| Causal claims | `alert.json -> causal_claims` | any: the event owner must see the DiD section before anyone acts |
| Runtime | scheduler | > 5x the median of the last 8 runs |

## Failure modes

| Symptom | Likely cause | Response |
|---|---|---|
| Exit 2, "sites not in site master" | new site without a timezone | add it to the site master; never default to UTC |
| Exit 2, "grain check failed" | upstream join fanned out | fix the feed; never de-duplicate at the grain silently |
| Large `utc_date_differs` jump | timestamp column switched to local time | check one site by hand against its local close time |
| A site excluded | feed outage or late load | rerun later; if permanent, report like-for-like and say so |
| Reclass episode flagged | journal entry moved cost between buckets | confirm with finance; report the bucket waterfall net of it |
| DiD labelled "design checks failed" | placebo non-zero or permutation p > alpha | report as accounting contribution only |
| Simpson reversal | mix moved against all segment rates | lead with rate at constant mix, not the headline |
| Metric version changed | `metrics.yml` edited | add a new version; old reports stay reproducible with the old one |

## Rollback
Run folders are immutable and keyed by `run_id`. To roll back, point `LATEST` at the previous run
(`echo <run_id> > artifacts/runs/LATEST`); the API serves whatever `LATEST` names. Metric definitions are
versioned, so a bad definition is rolled back by setting `data.metric_version` to the previous version. The
job never changes operations; it only writes evidence.

## Release checklist
1. `pytest` green, including recovery, Shapley efficiency, time-zone and snapshot-reproducibility tests.
2. `kpi-diagnostics demo` exits 0 (all recovery gates pass).
3. `kpi-diagnostics calibrate --seeds 5`: false-alert rate under budget.
4. Any change to `metrics.yml` is a new version with a changelog line; any config change changes every
   future `run_id`.
