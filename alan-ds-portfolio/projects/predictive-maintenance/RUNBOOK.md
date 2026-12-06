# Runbook: predictive maintenance

## Schedule
| Job | Cadence (example) | Command |
|---|---|---|
| Retrain + evaluate (batch) | weekly, after the work-order snapshot lands (`0 5 * * 1`) | `reliability run --data <snapshot dir> --out artifacts/runs` |
| Contract check before training | same job, first step | `reliability validate --data <snapshot dir>` |
| Scoring (streaming/micro-batch) | each telemetry window | registry `ACTIVE` model via `production.score_stream` |
| Label reconciliation + monitoring | daily | `reconcile_labels` + `monitor` (in `run_production`) |

Exit codes are the contract: 0 = ok, 2 = data contract violation (do not train; fix the data), anything
else = bug (page the owner).

## Monitoring signals and thresholds (from `configs/default.yaml`)
| Signal | Where | Warn | Action threshold | Action |
|---|---|---|---|---|
| Calibration ECE on reconciled labels | `production.monitoring.*.checks.calibration_ece` | – | > 0.05 (needs ≥ 200 resolved scores) | **rollback** |
| False-alarm rate (dedup alerts without failure within 10 steps) | `checks.false_alarm_rate` | – | > 0.90 | **rollback** |
| Score PSI vs offline test scores | `checks.score_psi` | ≥ 0.10 | ≥ 0.25 | retrain_review |
| Feature PSI (torque, rpm, tool wear) vs training block | `checks.feature_psi:*` | ≥ 0.10 | ≥ 0.25 | retrain_review |
| Alert-budget utilisation | `checks.alert_budget_utilisation` | ≥ 1.0 (queue saturated) | – | review budget size |
| Quarantined events (late, bad timestamp, no history) | `production.ingestion_log` | > 1% of events | > 5% | check upstream clocks/sensors |
| Freshness | `production.freshness.stale_devices` | > 0 | > 5% of devices | check gateways |
| Pending labels | `production.labels_pending` | growing for 3 runs | – | label pipeline delayed |
| Per-segment precision@k (L/M/H) and per-mode recall | `ai4i.segments`, `ai4i.failure_modes` | drop > 0.15 vs last release | – | hold release |

The committed run shows what these look like: before the drift every check was `ok`. After the drift,
torque PSI was 0.350, giving `retrain_review`. The feature-skew canary reached ECE 0.664, giving
`rollback`.

## Failure modes
| Symptom | Likely cause | Response |
|---|---|---|
| Exit 2 "label leakage" | a failure-mode column was added to `features` | remove it. Never override the guard |
| Exit 2 "split ... has N failures" | snapshot too short or too few failures | widen the window. Do not lower `min_positives_per_split` silently |
| Many `unit_conversion_C_to_K` rows suddenly | a device fleet firmware change | confirm the unit field upstream; conversion is automatic but should be expected |
| `late_beyond_skew` spike | gateway clock skew or a backlog | fix clocks; late events are quarantined, not scored |
| ECE alert with stable PSI | concept shift (failure mechanism changed) or a serving bug | roll back, then compare offline and online features for the same `inference_id` |
| PSI alert with stable ECE | covariate shift the model handles | retrain at the next window; no rollback |
| `range_check_sensors` > 0 in C-MAPSS train | a corrupt snapshot | investigate; the envelope is deliberately wide |

## Rollback
The model registry lives in `<run_dir>/registry`. Model versions are immutable (`models/<version>.json`),
and `ACTIVE` is a pointer backed by an append-only `history.jsonl`.

```bash
reliability rollback --registry artifacts/runs/<run_id>/registry --reason "ECE 0.08 > 0.05 on 2026-12-05"
```

Rollback re-activates the most recent earlier version that has **not** itself been rolled back, so
repeated rollbacks walk back instead of bouncing to a known-bad release. Run artifacts are immutable and
keyed by `run_id`. To roll back the *reporting*, point `artifacts/runs/LATEST` at the previous run id.
The API is read-only and never changes the registry.

## Release checklist
1. `pytest` is green, including the leakage tests and the CI-only cross-checks (sklearn, statsmodels,
   lifelines).
2. `reliability validate` passes on the new snapshot, and the cleaning-log counts are within the
   ranges seen before.
3. Offline gates on the time-ordered test block: precision@k ≥ the rule baseline, with a paired
   bootstrap lower bound > 0; ECE ≤ 0.05; no segment regresses by more than 0.15.
4. Register the new version and canary it on recent telemetry in shadow mode. Promote it only if
   monitoring returns `none` or `retrain_review`.
5. Any change to costs, the budget or a threshold in config changes `run_id`. Record the reason in the
   PR.
