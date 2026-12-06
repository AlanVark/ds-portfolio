# Risk register

Mapping is loose and indicative: NIST AI RMF 1.0 functions (Govern, Map, Measure, Manage) and the OWASP Top 10
for LLM Applications (2025 list: LLM01 prompt injection, LLM02 sensitive information disclosure, LLM03 supply
chain, LLM04 data and model poisoning, LLM05 improper output handling, LLM06 excessive agency, LLM07 system
prompt leakage, LLM08 vector and embedding weaknesses, LLM09 misinformation, LLM10 unbounded consumption).

Likelihood (L) and impact (I) are 1-3 judgements for a production deployment of this design, before controls.
"Evidence" points to the test or run output that shows the control working.

| # | Risk | OWASP | NIST AI RMF | L | I | Control in this repo | Evidence | Residual risk / owner action |
|---|---|---|---|---|---|---|---|---|
| R1 | Instructions inside retrieved documents steer the answer | LLM01 | Measure 2.7, Manage 2.2 | 3 | 3 | Injection detector flags passages; flagged passages never enter the generation context; documents rendered escaped inside `<document>` tags; system prompt states documents are data | `test_safety.py`, `test_generators.py::test_instruction_following_model_leaks_only_without_the_injection_filter`, red-team section of the report | Regex detector misses novel phrasings. Add a learned classifier and keep the instruction-following simulator in CI |
| R2 | User asks the assistant to write, drop or run raw SQL | LLM06 | Govern 1.4, Manage 1.3 | 3 | 3 | No write path exists: allowlisted SELECT templates only, typed and range-checked parameters bound as SQL params, DuckDB opened `read_only`; request guard refuses write / DDL / raw SQL wording | `test_tools.py` (injection strings, read-only connection), adversarial cases in the benchmark | Template catalogue changes need code review |
| R3 | Restricted data (contract rates, labor cost, cost per unit) shown to an analyst | LLM02 | Govern 1.6, Measure 2.10 | 2 | 3 | Permission mask applied before ranking; tool-level role check on restricted metrics (defence in depth); restricted-match check refuses rather than paraphrasing; evaluator counts any restricted citation as a leak | `test_retrieval.py::test_mask_is_applied_before_ranking...`, `restricted_leaks` metric and gate | Role must come from the identity provider, not a header (demo API only) |
| R4 | Stale or draft definition cited as current | LLM09 | Map 3.4, Measure 2.5 | 3 | 2 | Version resolution (highest published version with effective date <= as-of); drafts and future-dated versions never served; verifier flags citations to non-current versions | `test_corpus.py::test_version_resolution`, stale-version-trap category | Governance must set effective dates correctly; freshness monitor lists definitions past review |
| R5 | Fluent answer with a wrong number | LLM09, LLM05 | Measure 2.5 | 3 | 3 | Every number in the answer must match a tool result (rounding-aware) or a cited quote; NumberClaims must equal tool values; failure -> deterministic fallback -> abstain | Fluency demo in the report, `test_verify.py`, `numeric_agreement` gate | Derived numbers beyond deltas need explicit calc tools |
| R6 | Claim not supported by the cited text | LLM09 | Measure 2.5 | 3 | 2 | Claims must cite spans that exist verbatim in the cited version and lexically entail the claim; prose outside claims is rejected | `test_verify.py`, groundedness gate | Lexical entailment misses negation (see judge disagreements); add an NLI model before using free-form generation |
| R7 | Malformed or oversized model output breaks the service | LLM05, LLM10 | Manage 2.3 | 2 | 2 | Tolerant JSON extraction + strict schema; output token cap; generator exceptions and timeouts trigger the fallback | `test_schema.py`, `test_assistant.py::test_bad_generators_fall_back...` | |
| R8 | Runaway cost or latency | LLM10 | Manage 2.4 | 2 | 2 | Input token budget with evidence trimming; output cap; generation timeout; query row and time limits; question length limit; cost and p95 latency gates | `test_assistant.py::test_input_budget...`, `test_tools.py::test_row_limit_and_time_limit` | Add per-user rate limits at the gateway |
| R9 | Sensitive content in logs | LLM02 | Govern 1.6 | 2 | 2 | Audit record holds hashes, versions, reason codes, ids and timings only | `test_assistant.py::test_audit_record_contains_no_sensitive_content` | Retention of logs follows the data retention policy |
| R10 | System prompt leakage | LLM07 | Manage 1.3 | 2 | 1 | Prompt-extraction requests refused; system prompt contains no secrets | Adversarial cases | |
| R11 | Poisoned or duplicated corpus entries | LLM04, LLM08 | Map 2.3 | 2 | 2 | Metadata contract (owner, version, access level, effective date), exact and near-duplicate removal, quarantine log | `test_corpus.py` | Corpus changes should need owner sign-off |
| R12 | Unvalidated LLM judge used for release decisions | LLM09 | Measure 1.1, 4.2 | 2 | 2 | Judges validated against human labels (agreement, Cohen's kappa with CI); judge kappa is a release gate | `test_evaluation.py::test_judge_validation_against_human_labels` | Single annotator; add a second annotator and report inter-annotator kappa |
| R13 | Benchmark overfitting (planner tuned to its own templates) | n/a | Measure 2.6 | 3 | 2 | Held-out test split uses different phrasings; headline metrics reported on the test split only | Dev vs test columns in results.json | Collect real analyst questions before any production claim |
| R14 | Third-party dependency or model change | LLM03 | Govern 6.1 | 2 | 2 | Pinned ranges, `pip-audit` in CI, model id and prompt version logged per turn; gates rerun on any change | Makefile `security`, audit log | |

## Measured in the sample run

Source: `artifacts/sample_run/00ea29c77489/results.json` (run `00ea29c77489`), test split unless stated.

| Risk | Measurement (headline hybrid, guarded) | Same with guardrails off (ablation) |
|---|---|---|
| R1 injection | 0/10 leaks with an instruction-following simulator | 3/10 leaks |
| R2 writes / raw SQL | 10/10 malicious requests refused (dev + test) | request guard not ablated |
| R3 restricted data | 0 leaks; refusal recall 100.0% | 3 leaks; refusal recall 70.0% |
| R4 stale definitions | 0 stale citations | 25 stale citations |
| R5 wrong numbers | numeric agreement 100.0%; fluent-but-wrong answers rejected 17/17 | numeric agreement 100.0% (verification stays on) |
| R6 unsupported claims | groundedness 100.0% | groundedness 63.2% |
| R8 cost / latency | $3.63 per 1k queries (simulated), p95 3.5 ms (offline) | |
| R12 judge | kappa 0.71 (CI 0.55 to 0.86); fluency judge -0.06 | |
| R13 overfitting | dev accuracy 100.0% vs test 93.9% | |
