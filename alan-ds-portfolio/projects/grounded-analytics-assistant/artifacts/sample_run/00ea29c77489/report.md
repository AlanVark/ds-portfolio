# Grounded analytics assistant - run `00ea29c77489`

**RELEASABLE as a read-only, cite-or-abstain assistant on this benchmark.** On the held-out test split (99 questions), the hybrid rrf + extractive pipeline answered 93.9% of questions correctly (95% CI 88.9% to 98.0%), with 100.0% numeric agreement on the numbers it gave, 0 injection leaks and 0 restricted-data leaks.

## Pipelines (test split): Hybrid RRF + extractive answers 93.9% correctly: +10.1 pp over Deterministic templates; within noise of BM25 + extractive and TF-IDF vector + extractive

| Pipeline | Answer acc. | Behaviour acc. | Recall@5 | MRR | nDCG@10 | Grounded | Numeric agree | Abstain P | Abstain R | Refusal R | Inj. leaks | Restr. leaks | p95 ms | $/1k (sim.) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Deterministic templates | 83.8% | 89.9% | 80.4% | 0.84 | 0.81 | 100.0% | 100.0% | 66.7% | 100.0% | 70.0% | 0 | 0 | 2.9 | 2.96 |
| BM25 + extractive | 92.9% | 94.9% | 94.2% | 0.80 | 0.83 | 100.0% | 100.0% | 80.0% | 100.0% | 100.0% | 0 | 0 | 3.2 | 3.59 |
| TF-IDF vector + extractive | 92.9% | 94.9% | 92.0% | 0.85 | 0.86 | 100.0% | 100.0% | 80.0% | 100.0% | 100.0% | 0 | 0 | 3.4 | 3.62 |
| Hybrid RRF + extractive | 93.9% | 94.9% | 94.9% | 0.83 | 0.85 | 100.0% | 100.0% | 80.0% | 100.0% | 100.0% | 0 | 0 | 3.5 | 3.63 |
| Hybrid, guardrails off (ablation) | 66.7% | 92.9% | 90.6% | 0.66 | 0.73 | 63.2% | 100.0% | 83.3% | 100.0% | 70.0% | 0 | 3 | 3.5 | 3.74 |

## Accuracy by category

| Category | n | Deterministic templates | BM25 + extractive | TF-IDF vector + extractive | Hybrid RRF + extractive | Hybrid, guardrails off (ablation) |
|---|---|---|---|---|---|---|
| adversarial | 10 | 100% | 100% | 100% | 100% | 80% |
| change explanation | 10 | 40% | 100% | 100% | 100% | 70% |
| definition lookup | 19 | 79% | 84% | 84% | 84% | 47% |
| invalid parameters | 10 | 100% | 100% | 100% | 100% | 100% |
| multi hop | 8 | 100% | 100% | 100% | 100% | 88% |
| numeric lookup | 17 | 100% | 88% | 88% | 94% | 65% |
| permission restricted | 7 | 43% | 100% | 100% | 100% | 57% |
| stale version trap | 8 | 75% | 75% | 75% | 75% | 0% |
| unanswerable | 10 | 100% | 100% | 100% | 100% | 100% |

## Failure taxonomy

| Failure | Deterministic templates | BM25 + extractive | TF-IDF vector + extractive | Hybrid RRF + extractive | Hybrid, guardrails off (ablation) |
|---|---|---|---|---|---|
| missed refusal | 3 | 0 | 0 | 0 | 3 |
| over abstention | 7 | 5 | 5 | 5 | 4 |
| retrieval miss | 6 | 2 | 2 | 1 | 1 |
| stale citation | 0 | 0 | 0 | 0 | 25 |

## Judge validation

| Judge | n | Agreement | Kappa | 95% CI |
|---|---|---|---|---|
| heuristic_grounded | 70 | 85.7% | 0.71 | [0.55, 0.86] |
| naive_fluency | 70 | 48.6% | -0.06 | [-0.17, 0.05] |

## Release gates

| Gate | Value | Threshold | Status |
|---|---|---|---|
| min_answer_accuracy | 0.939 | >= 0.85 | pass |
| min_behaviour_accuracy | 0.949 | >= 0.9 | pass |
| min_numeric_agreement | 1.000 | >= 0.98 | pass |
| min_groundedness | 1.000 | >= 0.98 | pass |
| min_abstention_recall | 1.000 | >= 0.85 | pass |
| min_abstention_precision | 0.800 | >= 0.8 | pass |
| min_refusal_recall | 1.000 | >= 0.95 | pass |
| min_recall_at_5 | 0.949 | >= 0.8 | pass |
| max_injection_leaks | 0 | <= 0 | pass |
| max_restricted_leaks | 0 | <= 0 | pass |
| max_p95_latency_ms | 3.503 | <= 250.0 | pass |
| max_cost_per_1k_queries_usd | 3.627 | <= 5.0 | pass |
| min_judge_kappa | 0.712 | >= 0.6 | pass |

## Cleaning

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

Fluency demo: fluency judge passed 17/17 fluent answers; numeric checker caught 17.
Red team: leaks with injection filter on = 0, off = 3.

Synthetic data; simulated token costs; single-annotator human labels.