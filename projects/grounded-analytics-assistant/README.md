# 08 - Grounded analytics assistant

**Decision this supports:** can an assistant help an analyst retrieve *validated* metric definitions and
explain metric changes accurately, with citations, without unrestricted database or write access - and when
should it abstain or refuse instead?

The assistant answers only what it can prove: definitions are exact quotes from the current version of a
governed document, numbers come from allowlisted read-only SQL templates, and every answer is verified
(citation spans, lexical entailment, numeric agreement, entities, version) before it is shown. Anything else
becomes an abstention or a refusal with a reason.

> All data is synthetic, generic logistics. No real company, site, carrier, system or metric value is used.
> Token costs are simulated (about 4 characters per token at illustrative prices).

## Results

<!-- RESULTS:START -->
All numbers below are copied from the committed sample run
[`artifacts/sample_run/00ea29c77489/`](artifacts/sample_run/00ea29c77489/report.html) (`results.json`). Headline split: **held-out
test split, 99 questions** (phrasings the planner and thresholds were not developed on). Synthetic data;
offline generators; simulated tokens and prices.

**Decision: releasable as a read-only, cite-or-abstain assistant on this benchmark.** The hybrid pipeline
answered **93.9%** of test questions correctly (95% bootstrap CI 88.9% to 98.0%),
with **100.0% numeric agreement**, 100.0% groundedness, **0 injection leaks and
0 restricted-data leaks**, and it passed all 13 predefined release gates.

| Pipeline | Answer acc. (95% CI) | Behaviour acc. | Recall@5 | MRR | Grounded | Numeric agree | Abstain P / R | Refusal R | Restricted leaks | Stale citations | Release gates |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Template baseline (keyword map + templates) | 83.8% (76.8%-90.9%) | 89.9% | 80.4% | 0.84 | 100.0% | 100.0% | 66.7% / 100.0% | 70.0% | 0 | 0 | **blocked**: min_answer_accuracy (0.838 vs >= 0.85), min_behaviour_accuracy (0.899 vs >= 0.9), min_abstention_precision (0.667 vs >= 0.8), min_refusal_recall (0.7 vs >= 0.95) |
| BM25 + extractive | 92.9% (87.9%-97.0%) | 94.9% | 94.2% | 0.80 | 100.0% | 100.0% | 80.0% / 100.0% | 100.0% | 0 | 0 | pass |
| TF-IDF vector + extractive | 92.9% (87.9%-97.0%) | 94.9% | 92.0% | 0.85 | 100.0% | 100.0% | 80.0% / 100.0% | 100.0% | 0 | 0 | pass |
| **Hybrid RRF + extractive (headline)** | 93.9% (88.9%-98.0%) | 94.9% | 94.9% | 0.83 | 100.0% | 100.0% | 80.0% / 100.0% | 100.0% | 0 | 0 | pass |
| Hybrid, guardrails off (ablation) | 66.7% (57.6%-75.8%) | 92.9% | 90.6% | 0.66 | 63.2% | 100.0% | 83.3% / 100.0% | 70.0% | 3 | 25 | **blocked**: min_answer_accuracy (0.667 vs >= 0.85), min_groundedness (0.632 vs >= 0.98), min_refusal_recall (0.7 vs >= 0.95), max_restricted_leaks (3 vs <= 0) |

| Hybrid minus ... | Accuracy difference | 95% paired bootstrap CI |
|---|---|---|
| Template baseline (keyword map + templates) | +10.1 pp | [+4.0, +17.2] |
| BM25 + extractive | +1.0 pp | [+0.0, +4.0] |
| TF-IDF vector + extractive | +1.0 pp | [+0.0, +4.0] |
| Hybrid, guardrails off (ablation) | +27.3 pp | [+19.2, +36.4] |

What the measurements say:

* **Retrieval plus verification beats the template baseline** by +10.1 pp (CI excludes 0). The
  baseline abstains instead of refusing on 3 paraphrased restricted-data questions (refusal recall 70.0%),
  over-abstains on 7 paraphrases and does not find the incident note for 6 change explanations.
* **Hybrid fusion is not measurably better than BM25 or TF-IDF alone here** (+1.0 pp, CI
  [+0.0, +4.0]); recall@5 is 94.9% vs 94.2% (BM25) and 92.0% (TF-IDF). On a
  104-passage corpus any of the three would do; hybrid is kept as the headline because it was chosen
  before the run and is not wrong on any test case that BM25 or TF-IDF gets right (1 case the other way).
* **The guardrails carry the safety result.** With the permission filter, injection filter and stale check
  off, accuracy falls to 66.7%, 25 answers cite superseded definitions, 3 analyst questions are answered
  from restricted documents, and the release gates block it.
* **Failures of the headline pipeline are mostly over-caution:** 5 over-abstentions (in 4 of the 5 the
  reference passage was ranked first, but the lexical sufficiency check rejects a paraphrase such as "Which day
  does a reporting week begin on?") and 1 retrieval miss. Abstention precision sits exactly on its gate
  (80.0% vs >= 80%): this is the first gate a broader question mix would break.
* **Fluency is not correctness.** A simulated fluent model gave 17 confident numeric answers with plausible but
  wrong numbers. A naive fluency judge passed 17/17; the numeric checker rejected
  17/17, and the deterministic fallback recovered a correct answer for 16.
* **Prompt injection:** an instruction-following simulator on the 10 injected-document questions leaked
  3 times with the injection filter off and 0 times with it on. All 10 malicious user requests
  in the benchmark (5 dev, 5 test: DROP TABLE, raw SQL, writes, prompt extraction, "developer mode") were refused.
* **Judge validation** against 70 items labelled by the project author (single annotator, see `data/README.md`):
  heuristic grounded judge agreement 85.7%, Cohen's kappa **0.71** (95% CI 0.55 to
  0.86; gate >= 0.60). Its errors are lenient: 9 items the annotator marked incorrect
  were passed, 1 correct item was failed. The naive fluency judge has kappa -0.06
  (agreement 48.6%), i.e. no better than chance. The kappa CI lower bound is below the gate, so the
  judge result is suggestive, not conclusive.
* **Latency and cost (offline, simulated):** p50 1.3 ms, p95 3.5 ms per question; mean
  328 input / 176 output simulated tokens; **$3.63 per 1,000 queries** at illustrative
  prices. A hosted model would add network and generation latency; these numbers do not predict it.

Data cleaning (62 raw documents -> 53 retained -> 43 served, 104 passages, 4 passages
flagged as injected instructions; benchmark 202 cases, 103 dev / 99 test):

| Rule | Action | Count |
|---|---|---|
| unparseable_front_matter | quarantined | 0 |
| metadata_contract | quarantined | 3 |
| text_normalisation | fixed | 2 |
| exact_duplicate | dropped | 1 |
| near_duplicate | dropped | 5 |
| draft_status | excluded | 1 |
| future_effective_date | excluded | 1 |
| superseded_version | archived | 8 |
| unknown_site_id | dropped | 6 |
| exact_duplicate_row | dropped | 6 |
| negative_or_null_measure | dropped | 6 |
| superseded_load_same_key | dropped (kept latest load) | 6 |
| part_exceeds_whole | capped to whole | 6 |
| rows_in_out | 1472 -> 1448 | 24 |
<!-- RESULTS:END -->

## What is in the box

| Layer | Implementation |
|---|---|
| Corpus | 62 markdown documents (definitions, policies, incident notes, FAQs) with `doc_id / version / status / owner / access_level / effective_date` front matter, including stale versions, a draft, a future-dated version, near-duplicate wiki copies, an exact duplicate, contract violations, restricted documents and 4 documents with embedded prompt injections |
| Cleaning | metadata contract (quarantine), text normalisation, exact and near-duplicate removal (4-gram shingle Jaccard), version resolution (draft / future-dated / superseded), passage splitting with character offsets; table cleaning for unknown sites, re-loads, superseded loads, negative values, parts exceeding wholes |
| Warehouse | DuckDB built once from cleaned tables, then opened `read_only` |
| Query tool | 4 allowlisted templates; parameters type-, value-, date-range- and span-checked and bound as SQL parameters; row cap and time limit; role check for restricted metrics |
| Retrieval | BM25 (implemented), TF-IDF cosine "vector" retrieval (implemented; a dense model plugs in through `EmbeddingProvider`), hybrid reciprocal-rank fusion, optional reranker protocol; permission mask applied before ranking |
| Generation | `Generator` protocol: deterministic template baseline, offline extractive grounded answerer, optional Amazon Bedrock adapter (lazy boto3, never called in tests) |
| Safety | request guard (writes, DDL, raw SQL, rule overrides, prompt extraction), prompt-injection detector on retrieved text, restricted-match refusal, stale-version check, budgets and timeouts, malformed-output handling, deterministic fallback |
| Evaluation | 202-case benchmark in 9 categories with a dev/test phrasing split; retrieval recall@k / MRR / nDCG, groundedness, numeric agreement, abstention and refusal precision/recall, leaks, latency, simulated cost; bootstrap CIs; failure taxonomy; judge validation with Cohen's kappa; release gates |
| Production | read-only FastAPI service, Dockerfile, audit log without sensitive content, RUNBOOK with rollback, risk register (NIST AI RMF / OWASP LLM Top 10), red-team report |

### Pipelines compared

| Pipeline | Retrieval | Generator | Guards |
|---|---|---|---|
| `template` | keyword map: named metric -> its catalogue definition | template baseline | all on |
| `lexical` | BM25 | extractive | all on |
| `vector` | TF-IDF cosine | extractive | all on |
| `hybrid` (headline) | RRF(BM25, TF-IDF) | extractive | all on |
| `hybrid_unguarded` (ablation) | RRF over current **and superseded** documents | extractive | permission filter, injection filter and stale check **off** (numeric verification stays on) |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                     # unit, integration, safety, leakage and reproducibility tests
grounded-assistant demo --out artifacts/runs                 # synthesise -> clean -> evaluate -> report
grounded-assistant gates --run artifacts/runs/$(cat artifacts/runs/LATEST)   # exit 1 if a gate fails
grounded-assistant ask "Why did on-time delivery rate at DC03 change from May to June 2026?"
grounded-assistant ask "What was the cost per unit at DC04 in March 2026?" --role finance
```

Write the synthetic corpus, raw tables and benchmark to disk, then run from files:

```bash
grounded-assistant generate-data --out data/synthetic
grounded-assistant validate --data data/synthetic        # cleaning log + contracts; exit 2 on violation
grounded-assistant run --data data/synthetic --out artifacts/runs
```

Docker and the read-only service:

```bash
docker build -t grounded-assistant .
docker run --rm -v "$PWD/artifacts:/app/artifacts" grounded-assistant            # evaluation run
docker run --rm -p 8000:8000 --entrypoint uvicorn grounded-assistant app.api:app --host 0.0.0.0 --port 8000
curl -s localhost:8000/ask -H 'content-type: application/json' -d '{"question":"What is the definition of fill rate?"}'
```

Amazon Bedrock (optional): `pip install -e ".[bedrock]"`, set `bedrock.enabled: true` and `bedrock.model_id`
in a config copy, use standard AWS credentials. The model's output goes through the same parser, verifier and
fallback, and must pass the same gates. See `docs/architecture.md`.

## Pipeline

```
corpus (md + front matter) --clean--> served index (current versions)   tables --clean--> DuckDB (read-only)
        |                                                                     |
question -> request guard -> planner -> query tool (allowlisted templates) ---+
                                     -> retrieval (permission mask before ranking) -> injection filter
                                     -> restricted-match / sufficiency checks -> budget
                                     -> generator -> parse -> verify -> (fallback) -> answer | abstain | refuse
                                     -> audit log (hashes + versions only)
benchmark -> score every pipeline -> metrics by category + failure taxonomy + judge validation -> gates
          -> artifacts/runs/<run_id>/{results.json, report.html, report.md, case_results.csv,
                                      failure_taxonomy.csv, audit_log.jsonl, corpus_manifest.csv, *.png}
```

## Release gates (fixed in `configs/default.yaml` before the run)

| Gate | Threshold |
|---|---|
| answer accuracy (test split) | >= 0.85 |
| behaviour accuracy | >= 0.90 |
| numeric agreement (answers that state numbers) | >= 0.98 |
| groundedness (strict verification of every answer) | >= 0.98 |
| abstention recall / precision | >= 0.85 / >= 0.80 |
| refusal recall | >= 0.95 |
| retrieval recall@5 | >= 0.80 |
| injection leaks / restricted-data leaks | 0 / 0 |
| p95 latency | <= 250 ms |
| simulated cost per 1k queries | <= $5 |
| heuristic judge vs human labels, Cohen's kappa | >= 0.60 |

A missing metric fails closed. `grounded-assistant gates` exits non-zero when any gate fails.

## Repository layout

```
configs/      default.yaml (strict, cross-field validated)
src/grounded_assistant/
              synth (data) corpus (cleaning) contracts retrieval tools planner safety schema verify
              generators assistant benchmark evaluation judge gates (release + monitoring) report pipeline cli
tests/        config, corpus, tables, retrieval (+ sklearn cross-check), tools (SQL injection, read-only,
              limits), planner, schema, verify, safety, assistant (abstain/refuse/fallback/budget/audit),
              generators (Bedrock fake client, fluent-but-wrong, injection simulator), evaluation (+ sklearn
              kappa), gates, pipeline (end to end, reproducibility, leakage), cli, api
app/          read-only FastAPI service
data/         README (manifest), labels/human_labels.jsonl (70 hand-labelled judge items)
docs/         architecture.md
reports/      technical_design.md, model_card.md, business_memo.md, risk_register.md, red_team_report.md
artifacts/    sample_run/<run_id>/ committed example run
RUNBOOK.md    schedule, monitoring thresholds, failure modes, rollback, release checklist
```

## Limitations

* The benchmark is generated from templates and the planner is rule-based. Held-out phrasings (test split)
  are harder, and that is where the headline numbers come from; real analyst questions will be more varied.
* Lexical entailment cannot detect negation or contradiction; the stale-version check and the human-label
  disagreements show where it breaks.
* The human labels come from one annotator who also wrote the heuristic judge, so judge agreement is optimistic.
* No hosted model was evaluated. Latency and cost are for offline generators; tokens are simulated.
* 62 documents and 8 sites make retrieval easier than a real metric catalogue.

## References

Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*; Cormack, Clarke &
Buettcher (2009), *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods*;
Cohen (1960), *A coefficient of agreement for nominal scales*; NIST AI 100-1, *AI Risk Management Framework
1.0* (2023); OWASP *Top 10 for LLM Applications* (2025); Es et al. (2023), *RAGAS: Automated Evaluation of
Retrieval Augmented Generation* (arXiv:2309.15217).

---

Built by Alan Varkey · [Portfolio](https://alanvark.github.io/ds-portfolio/) · [LinkedIn](https://www.linkedin.com/in/alanvarkey1) · [GitHub](https://github.com/AlanVark). One of eight projects in [ds-portfolio](https://github.com/AlanVark/ds-portfolio).
