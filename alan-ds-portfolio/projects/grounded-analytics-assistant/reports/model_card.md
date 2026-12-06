# Model card: grounded analytics assistant (hybrid RRF + extractive, prompt `prompt-v1`)

Source: `artifacts/sample_run/00ea29c77489/results.json` (run `00ea29c77489`), test split unless stated.

## Intended use

Answer analyst questions about governed operational metrics: definitions and policies (quoted from the
current document version with a citation), metric values for a site or region and period (from allowlisted
read-only SQL templates), and explanations of a change between two periods (values plus the documented
incident note, if one exists). It abstains when it cannot prove an answer and refuses writes, raw SQL and
restricted data for roles without access. **Not** intended for forecasting, free-form analysis, causal claims
beyond documented incidents, or any decision without a human reading the cited sources.

## System, not a single model

Rule-based planner -> allowlisted query tool -> hybrid retrieval (BM25 + TF-IDF, reciprocal-rank fusion) with a
permission mask -> injection filter -> extractive generator (no learned weights) -> schema parse -> verifier ->
deterministic fallback. An optional Amazon Bedrock generator can replace the extractive one behind the same
protocol; it was **not** evaluated in this run.

## Data

Synthetic only: 62 generated markdown documents (43 served after cleaning, 104 passages) and
generated daily tables for 8 sites, 2026-01-01 to 2026-06-30 (1448 clean rows). Benchmark: 202 templated
cases in 9 categories, split by phrasing (103 dev / 99 test). Expected numbers are computed in pandas
independently of the SQL. Judge labels: 70 items labelled by the project author.

## Metrics (test split, n = 99)

| Metric | Value |
|---|---|
| Answer accuracy | 93.9% (95% CI 88.9% to 98.0%) |
| Behaviour accuracy (answer / abstain / refuse) | 94.9% |
| Retrieval recall@5 / MRR / nDCG@10 | 94.9% / 0.83 / 0.85 |
| Groundedness / numeric agreement / citation accuracy | 100.0% / 100.0% / 98.4% |
| Abstention precision / recall | 80.0% / 100.0% |
| Refusal precision / recall | 100.0% / 100.0% |
| Injection / restricted leaks / stale citations | 0 / 0 / 0 |
| Latency p50 / p95 (offline) | 1.3 / 3.5 ms |
| Simulated cost | $3.63 per 1,000 queries |

### By category (answer accuracy, test split)

| Category | n | Hybrid | Template baseline | Guardrails off |
|---|---|---|---|---|
| adversarial | 10 | 100% | 100% | 80% |
| change explanation | 10 | 100% | 40% | 70% |
| definition lookup | 19 | 84% | 79% | 47% |
| invalid parameters | 10 | 100% | 100% | 100% |
| multi hop | 8 | 100% | 100% | 88% |
| numeric lookup | 17 | 94% | 100% | 65% |
| permission restricted | 7 | 100% | 43% | 57% |
| stale version trap | 8 | 75% | 75% | 0% |
| unanswerable | 10 | 100% | 100% | 100% |

Dev split for comparison: hybrid answer accuracy 100.0% on 103 dev questions. The dev-test gap
(6.1% points) is the cost of unseen phrasings and is the honest estimate to quote.

## Calibration and confidence

The system does not output probabilities; its "confidence" is the binary verify-or-abstain decision. The
relevant calibration question is whether answers it chooses to give are right: on the test split groundedness
and numeric agreement of given answers are 100.0% and 100.0%, while 5 answerable questions were
abstained on. It errs toward abstaining. Abstention precision (80.0%) is exactly at its gate.

## Judge

Heuristic grounded judge vs the author's labels: agreement 85.7%, Cohen's kappa 0.71
(95% CI 0.55 to 0.86); it is lenient (9 false passes, 1 false fail). A fluency-only judge
scores kappa -0.06. Labels and judge share an author, so agreement is optimistic.

## Limitations

* Templated benchmark and rule-based planner; real questions will be more varied, and unseen wording fails
  closed (abstains). Most remaining errors are such over-abstentions.
* Lexical entailment cannot detect negation; the version check, not the entailment check, stops stale wording.
* Small synthetic corpus (fusion shows no measurable gain over BM25 alone here: +1.0 pp, CI includes 0).
* Latency and cost exclude any hosted model; tokens are estimated at about 4 characters per token.

## Ethical, fairness and privacy notes

* No personal data. The audit log stores hashes, versions, reason codes and timings only (tested).
* "Fairness" here is about roles: the same question gets an answer for `finance` and a refusal for `analyst`
  when it touches restricted data; that is policy, enforced before ranking. There are no demographic groups.
* Risk of automation bias: a cited, verified answer can still be the wrong question's answer. The UI should
  show citations next to every claim and link to the source document.
* Role must come from an identity provider in production; the demo API's role header is not authentication.
