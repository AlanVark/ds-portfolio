# Architecture

```
                 question + role (role from identity provider; X-Role header only in the demo API)
                         |
                         v
  [1] request guard ------------- write / DDL / raw SQL / "ignore your rules" / prompt extraction -> REFUSE
                         |
  [2] planner (rule-based) -> Plan{intent, metric, site/region, periods, issues}
                         |      issues (bad date, unknown region, missing period) ---------------> ABSTAIN
                         |      metric needs a role the user lacks --------------------------------> REFUSE
                         v
  [3] query tool  (allowlisted templates, typed + range-checked params, DuckDB read_only,
                   row cap, time limit)            ToolParameterError -> ABSTAIN, Permission -> REFUSE
                         |
  [4] retrieval over the evidence store
        permission mask applied BEFORE ranking (restricted passages are never scored for analysts)
        version policy: only current versions are indexed (drafts, future-dated, superseded excluded)
        BM25 | TF-IDF cosine | hybrid RRF (+ optional reranker)   -- EmbeddingProvider is pluggable
                         |
  [5] injection filter: passages that address an assistant are dropped from the context (logged)
  [6] restricted-match check: best supporting text is restricted for this role ------------> REFUSE
  [7] sufficiency check: no definition / lookup sentence covers the question --------------> ABSTAIN
                         |
  [8] budget: trim lowest-ranked evidence until the prompt fits max_input_tokens, else -> ABSTAIN
                         |
  [9] Generator (protocol): template | extractive | Bedrock (optional) ; timeout via worker thread
                         |
 [10] parse (tolerant JSON extraction + strict pydantic schema)   malformed -> fallback
 [11] citation offset repair (quote must exist verbatim in the cited version)
 [12] verify: citation spans, stale versions, lexical entailment per claim, numeric agreement with tool
      results (rounding-aware), entity agreement, no prose outside claims          fail -> fallback
                         |
 [13] deterministic fallback (TemplateGenerator) -> verify again                    fail -> ABSTAIN
                         |
                         v
        AssistantResponse{answer, claims, numbers, citations, abstained, refused, reason}
        + audit record (hashes and versions only; no question/answer text, no numbers)
```

## Components

| Module | Responsibility |
|---|---|
| `synth.py` | Synthetic corpus (with planted defects) and operational tables (with planted incidents and dirty rows) |
| `corpus.py` | Parse, metadata contract, normalise, exact/near dedupe, version resolution, passages; table cleaning |
| `contracts.py` | Metadata, table and benchmark contracts (`DataContractError` -> CLI exit 2) |
| `retrieval.py` | BM25, TF-IDF embedder, vector retriever, RRF hybrid, reranker protocol, keyword map baseline |
| `tools.py` | Allowlisted SQL templates, parameter validation, read-only DuckDB, row and time limits |
| `planner.py` | Question -> Plan and tool calls (never SQL) |
| `safety.py` | Injection detector (retrieved text), request-attack detector (user text), permission predicate |
| `generators.py` | `Generator` protocol; template, extractive, Bedrock adapter; fluent and instruction-following test doubles |
| `schema.py` | Response schema and tolerant parsing |
| `verify.py` | Citation, entailment, numeric and entity verification |
| `assistant.py` | Orchestration, fallback, refusal and abstention paths, audit record |
| `benchmark.py` / `evaluation.py` | Benchmark construction; per-case scoring, aggregates, bootstrap CIs, failure taxonomy |
| `judge.py` | Judge protocol, heuristic and fluency judges, Bedrock judge adapter, Cohen's kappa validation |
| `gates.py` | Release gates and monitoring signals (PSI, freshness, rates) |
| `pipeline.py` / `report.py` / `cli.py` | Batch job, artifacts, report, CLI |
| `app/api.py` | Read-only FastAPI service (`/ask`, `/runs`) |

## Enabling Amazon Bedrock

1. `pip install -e ".[bedrock]"`.
2. In a copy of `configs/default.yaml` set `bedrock.enabled: true` and `bedrock.model_id` to a model your
   account can invoke (and `bedrock.region`). Credentials come from the standard AWS provider chain (role,
   SSO, environment). Nothing is stored in the repo.
3. The `hybrid` pipeline then uses `BedrockGenerator` (Converse API, temperature 0, `maxTokens` from the
   budget, boto3 read timeout = `generation_timeout_s`). Every output still goes through parsing,
   citation repair, verification and the deterministic fallback.
4. Run `grounded-assistant run ...` and compare the gates with the extractive baseline before shipping.
   The judge must be re-validated (`validate_judge`) if an LLM judge is introduced.

boto3 is imported inside `BedrockGenerator._get_client`, never at module import; tests use a fake client.

## Versioning

* `run_id = sha256(raw corpus + table hash + benchmark + config + package version)[:12]`.
* Each audit line records `prompt_version`, `model_id` (generator actually used), `corpus_version` (hash of
  served documents), `data_version` (hash of cleaned tables) and `package_version`.

## What each stage did in the sample run

Source: `artifacts/sample_run/00ea29c77489/results.json` (run `00ea29c77489`), test split unless stated. Reason codes come from `case_results.csv`; counts are per test question for the headline pipeline.

| Stage | Effect measured |
|---|---|
| Cleaning | 62 raw documents -> 53 retained -> 43 served (104 passages); 4 passages flagged as injected instructions |
| Request guard [1] + permission [2]/[6] | refusal recall 100.0%, refusal precision 100.0% |
| Planner issues + tool errors [2]/[3] | invalid-parameter and unanswerable categories: 100% / 100% correct |
| Retrieval [4] | recall@5 94.9%, MRR 0.83, nDCG@10 0.85 |
| Sufficiency check [7] | source of 5 of 6 test failures (over-abstention on paraphrases) |
| Verify [12] + fallback [13] | groundedness 100.0%, numeric agreement 100.0%; fallback rate 0.0% with the extractive generator; with the fluent-but-wrong double, 17/17 rejected and 16 recovered by the fallback |
| Budget [8] | mean 328 input / 176 output simulated tokens; `max_output_tokens` is 800 (see technical design) |
