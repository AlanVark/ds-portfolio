# RUNBOOK: experimentation toolkit

## What runs, when

| Job | Trigger | Command | Output |
|---|---|---|---|
| Plan | before launch, on every config change | `exptoolkit --config <exp.yaml> plan --out reports/<exp>_prereg.md` | preregistration markdown (commit it before launch) |
| Selector gate | CI on every config PR | `exptoolkit --config <exp.yaml> select` | exit 3 blocks the merge if the design is refused |
| Health check (SRM, missingness) | daily while running | `exptoolkit --config <exp.yaml> validate --data <export.csv>` | contract JSON; **do not read effects** |
| Readout | once, at the planned horizon (or at a planned group-sequential look) | `exptoolkit --config <exp.yaml> analyze --data <export.csv> --out artifacts/runs` | `artifacts/runs/<run_id>/` |
| Validation suite | on every release of the package | `exptoolkit simulate --out artifacts/validation` | `artifacts/validation/<id>/` |

## Monitoring signals and thresholds

| Signal | Threshold | Action |
|---|---|---|
| SRM chi-square p | < 0.001 | stop the readout; investigate assignment, bot filtering, logging. Effects are not interpreted. |
| Differential missing outcomes | > 2 pp between arms | treat as a data incident; complete-case estimates may be biased |
| Pre-period covariate balance (CUPED) | p < 0.001 | suspect broken randomization or a covariate that is not pre-treatment |
| Cleaning drops | > 1% of rows in any rule | review the rule and upstream export before analysing |
| Selector status | `refuse` | fix the design; never override in the readout |
| Validation suite | any *valid* test with rate > α + 3 MC SE | release blocker: a numerical or logic regression |
| Peeking | anyone reading effects between planned looks | the readout must use the group-sequential boundaries, not 1.96 |

## Failure modes

| Failure | Symptom | Fix |
|---|---|---|
| Data file missing / unreadable | exit code 2, "data file not found" | run `scripts/download_data.py` or pass `--data` |
| Contract violation (missing column, constant metric, empty arm) | exit code 2 | fix the export; do not patch the data by hand |
| Design refused | exit code 3 | change `planned_analysis` / stopping rule as the message says |
| Config typo | pydantic ValidationError at start-up | configs are strict (`extra="forbid"`) |
| Run already exists | log "artifacts are immutable" | expected: same data + config + version gives the same run_id |
| Few clusters (< 30) | selector warning | add clusters, or use a cluster-level randomization test |

## Rollback

Run folders are immutable and keyed by content hash, so rollback is a pointer change: write the previous
run_id into `artifacts/runs/LATEST`. A package release that fails the validation suite is reverted by pinning
the previous version; old run folders remain reproducible because the version is part of the run_id.

## Release checklist

1. `ruff check .` and `pytest` green (CI also runs the scipy/statsmodels cross-checks and the API tests).
2. `exptoolkit simulate` on the default config: every valid test holds alpha; naive analyses still over-reject
   (if a naive analysis stops over-rejecting, the simulation is broken, not fixed).
3. `exptoolkit plan` for the default config regenerates without diff, or the diff is explained.
4. `bandit -q -r src app` and `pip-audit` clean.
5. Bump `__version__`; note behaviour changes in the README.

## Ownership and access

The API (`app/api.py`) is read-only over finished runs; it cannot start an analysis or change a decision. No
credentials are needed or stored. The core package makes no network calls; only `scripts/download_data.py` does.
