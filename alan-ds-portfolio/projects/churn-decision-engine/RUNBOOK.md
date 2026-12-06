# Runbook: churn decision engine

## Schedule
Monthly batch on the first working day, after the transaction extract for the previous month has landed
(example cron: `0 6 2 * *`):

```bash
export CHURN_ID_SALT=...            # from the secret store; never in git or config
churn-engine run --data s3://bucket/extracts/transactions_<yyyymm>.csv.gz \
                 --hillstrom data/raw/hillstrom.csv --out artifacts/runs
```

For a local run replace the S3 path with a file path. Airflow or Prefect can wrap the same CLI call. The exit
code is the contract: 0 = success, 2 = data contract or registry violation, anything else = bug.

Between retrains, score a fresh extract with the registered model of the last approved run:

```bash
churn-engine score --data <extract> --run-dir artifacts/runs/$(cat artifacts/runs/LATEST) --out scored.csv
```

## Human approval (required)
Each run writes `recommendations.csv` with `approval_status = PENDING_HUMAN_APPROVAL`. Nothing is exported
until a named person calls `decision.approve(recs, approver, note)`; `export_for_execution` raises
`ApprovalRequiredError` otherwise and only ever exports the `offer` arm (holdout rows are never contacted).
Before approving, the reviewer checks: selection rate by country group (`scoring.selection_by_group`), the
alert list, the budget, and that the holdout share is intact.

## What to monitor

| Signal | Where | Threshold / action |
|---|---|---|
| Exit code | scheduler | non-zero: page the owner |
| Cleaning log | `cleaning_log.csv` | any rule's affected share moves > 2x vs last run: investigate the extract |
| Rows without customer id | `cleaning.summary` | > 30% of rows: upstream join broke |
| Sheet / extract overlap | `cleaning_log.csv` rule `sheet_overlap` | non-zero with `identical copies: False`: overlapping extracts disagree, stop |
| Feature PSI | `drift.csv`, `monitoring.features` | >= 0.10 warn, >= 0.25 alert |
| Score PSI | `monitoring.score_psi` | >= 0.25: do not approve the wave until reviewed |
| Unknown country rate | `monitoring.unknown_category_rate` | > 5%: retrain (encoder vocabulary is stale) |
| Staleness | `monitoring.staleness_days` | > 35 days between last transaction and scoring date |
| Calibration | `calibration.by_cohort` (snapshot rows) | ECE > 0.08 on the newest mature snapshot: recalibrate |
| Test ROC-AUC vs previous run | `metrics.test` | drop > 0.03: hold the wave, investigate |
| Experiment health | wave holdout share, SRM test | SRM p < 0.001: stop the wave and debug assignment |

Known, expected alerts in the sample run: `tenure_days`, `log_n_invoices`, `ipi_*`, `single_purchase` and
`q4_spend_share` drift because training snapshots (2010) can only see up to one year of history, while the
December 2011 scoring cohort has two. This is left-censoring by the data start, not a broken feed. It is the
main reason to retrain monthly on the newest mature snapshots once more history exists.

Alert budget: at most one page per run. Feature-PSI alerts are grouped into one ticket; only exit codes,
SRM failures and score PSI >= 0.25 page.

## Failure modes

| Symptom | Likely cause | Response |
|---|---|---|
| Exit 2, "missing required columns" | extract schema changed | fix the extract; never rename columns silently |
| Exit 2, "unparseable" | date or number format changed | fix the parser upstream; the threshold is 1% of rows |
| Exit 2, "no mature snapshot" | extract shorter than 90 days + history | supply at least 200 days |
| Exit 2 on `score`, sha256 mismatch | model files edited or corrupted | restore the run folder from storage; never hand-edit npz |
| Champion flips between runs | near-tie on calibration PR-AUC | expected; compare test metrics; pin `champion_metric` if needed |
| All customers selected from one country | value-weighted ranking + large wholesale accounts | review the fairness table; cap per group if the business requires |

## Rollback
Runs are immutable folders keyed by `run_id` (sha256 of data + config + version). To roll back, point `LATEST`
at the previous run (`echo <run_id> > artifacts/runs/LATEST`) and score with `--run-dir` of that run. The API
only reads files. A bad run can never contact a customer by itself because export requires approval.

## Release checklist
1. `pytest` green, including leakage, unknown-category, drift and registry tamper tests; CI also runs the
   sklearn/scipy cross-checks.
2. `churn-engine demo` succeeds; `churn-engine run` on the same `online_retail_II.csv.gz` and Hillstrom csv
   reproduces the sample run ID `bbf7069213f7` and its metrics for the committed config.
3. Any config change (thresholds, budget, salt env name) is reviewed; it changes every future `run_id`.
4. Model card updated if features, population or label definition changed.
