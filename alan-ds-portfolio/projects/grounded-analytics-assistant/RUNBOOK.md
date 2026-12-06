# RUNBOOK: grounded analytics assistant

## What runs

| Job | Command | Schedule | Output |
|---|---|---|---|
| Evaluation / release candidate | `grounded-assistant run --data <dir> --out artifacts/runs` | on every change to code, prompt, config, corpus or model id; nightly otherwise | `artifacts/runs/<run_id>/` + `LATEST` |
| Release check | `grounded-assistant gates --run artifacts/runs/<run_id>` | CI step after the run | exit 0 = releasable, 1 = blocked |
| Service | `uvicorn app.api:app` (container `grounded-assistant`) | always on | `/ask`, `/runs`, `/health` |
| Corpus refresh | regenerate / sync `corpus/`, then `grounded-assistant validate --data <dir>` | when documents change | cleaning log; exit 2 on contract violation |

Run folders are immutable. `run_id` changes whenever data, config, benchmark or package version changes; re-running
identical inputs rewrites the same folder (same metrics, new timings).

## Release checklist

1. `make lint test security` green (CI also runs the scikit-learn cross-checks and the FastAPI tests).
2. `grounded-assistant run` on the current corpus and benchmark; `gates` exits 0 for the headline pipeline.
3. Judge kappa gate passes (re-validate if the judge changed).
4. Red-team section: injection leaks with the filter on = 0.
5. Review the failure taxonomy diff against the previous release; any new failure class needs a ticket.
6. Record `run_id`, `prompt_version`, `model_id`, `corpus_version`, `data_version` in the release note.
7. Deploy the container with the same config file; smoke test `/health` and three `/ask` probes
   (definition, numeric, restricted -> refuse).

## Monitoring signals (computed by `gates.monitor_signals` on live turns)

| Signal | Alert above | Likely cause | First action |
|---|---:|---|---|
| abstain_rate | 0.40 | new question types, corpus gap, planner regression | sample abstentions by reason_code |
| refusal_rate | 0.20 | attack traffic or a role mapping error | check role source; review request_policy hits |
| fallback_rate | 0.10 | model/provider degradation, prompt change | compare model_id / prompt_version with last release |
| verification_failure_rate | 0.05 | model inventing numbers or misquoting | roll back model or prompt |
| injection_flag_rate | 0.10 | poisoned documents in the corpus | quarantine the documents named in evidence_ids |
| intent_mix_psi (vs benchmark) | 0.25 | traffic no longer resembles the benchmark | extend the benchmark before trusting gates |
| p95 latency | 250 ms (offline generators) | slow provider or warehouse | check tool elapsed_ms vs generator latency |
| corpus documents past review | any | stale definitions | notify document owners |

Alert budget: at most 3 pages per week; signals above threshold for one day open a ticket, two consecutive
days page the owner.

## Failure modes and responses

| Failure | Symptom | Response |
|---|---|---|
| Corpus contract violation | `validate` / `run` exits 2, quarantine list in the log | fix metadata at source; never hand-edit the served index |
| Same doc+version with different content | `DataContractError` | owner must bump the version |
| Warehouse missing or locked | tool errors -> abstentions with `tool_error` | rebuild the DuckDB file from the latest clean load |
| Provider outage / timeout | `fallback_used` rises, generator_used = template-v1 | none needed; answers stay deterministic. Page if > 1 hour |
| Prompt injection found in a new document | injection_flag_rate up | quarantine document, add pattern + regression case |
| Gate failure on a candidate | `gates` exits 1 | do not deploy; inspect failure taxonomy |

## Rollback

1. The service reads one config and one corpus/warehouse snapshot. Keep the previous container image tag,
   config file and data snapshot for every release.
2. To roll back: redeploy the previous image tag with the previous config, and point `ASSISTANT_DATA_DIR` at the
   previous snapshot. No data migration is involved (the system is read-only).
3. If only the model or prompt changed: set `bedrock.enabled: false` (extractive generator) or restore the
   previous `model_id`; the deterministic path needs no external service.
4. Confirm with `/health` and the three smoke probes, then rerun `gates` on the restored configuration and
   attach the run_id to the incident.

## Security notes

* No write credentials exist anywhere in the service. DuckDB is opened `read_only`.
* The demo API takes the role from `X-Role`; production must derive it from the identity provider.
* Logs contain hashes, ids, versions and timings only.
