# Technical design

## Problem framing

Analysts ask two kinds of questions about operational metrics: *what does this metric mean* (definitions,
inclusion rules, policies) and *what was it / why did it move* (numbers over a site and period, and the
documented events behind a change). A wrong definition or a wrong number in a weekly review costs more than
"I don't know". The decision is therefore not "can a model answer" but **can an assistant answer only when it
can prove the answer from validated sources and governed queries, and otherwise abstain or refuse.**

Success criteria (fixed as release gates before the sample run): answer accuracy on held-out phrasings,
numeric agreement with the warehouse, groundedness of every cited claim, abstention and refusal recall,
zero injection or restricted-data leaks, bounded latency and cost, and a judge that agrees with a human.

## Assumptions

* Metric definitions live in documents with an owner, a version, an effective date and an access level.
  Governance (not the assistant) decides which version is in effect; the assistant enforces it.
* Numbers must come from governed queries, never from text or model memory.
* Users have roles; restricted data is visible only to some roles.
* A deterministic answer that is slightly stilted is preferable to a fluent one that might be wrong.

## Method and alternatives

| Component | Choice | Alternatives rejected (and why) |
|---|---|---|
| Data access | Allowlisted parameterised SQL templates, typed and range-checked parameters, read-only DuckDB | Text-to-SQL (unbounded, injection-prone, hard to verify); a database user with SELECT on everything (still exposes restricted tables and unbounded scans) |
| Retrieval | BM25 and TF-IDF implemented from scratch, fused with RRF; reranker protocol | Dense embeddings only (not available offline; also miss exact metric names and site codes); BM25 only (misses bigram phrasing). Dense models are drop-in via `EmbeddingProvider` |
| Evidence policy | Permission mask applied before ranking; only current versions indexed; injection-flagged passages kept out of context | Post-hoc filtering of generated text (leaks happen before you can filter) |
| Generation | Provider-neutral `Generator` protocol; deterministic template baseline; offline extractive answerer; optional Bedrock adapter | A single hosted model with no baseline (no way to tell whether retrieval or the model caused an error) |
| Output | Structured schema: claims each backed by citations or tool numbers | Free text with footnotes (cannot be verified mechanically) |
| Verification | Exact span check per cited version, lexical entailment per claim, rounding-aware numeric agreement, entity agreement, no prose outside claims, stale-version check; deterministic fallback | Trusting citations the model emits (models cite plausible but wrong spans); NLI model (not available offline; listed as next step) |
| Planner | Rule-based intent/parameter extraction | LLM planner (possible behind the same `Plan` contract; would need its own evaluation) |
| Evaluation | ~200-case benchmark in 9 categories with dev/test phrasing split; separate retrieval, groundedness, numeric, abstention, refusal, leak, latency and cost metrics; bootstrap CIs; failure taxonomy | One "accuracy" number (hides whether failures are retrieval, numbers, or safety) |
| Judge | Heuristic grounded judge validated against human labels with Cohen's kappa; LLM judge interface | Unvalidated LLM-as-judge (the fluency judge shows how misleading that can be) |

## Why each benchmark category exists

| Category | Failure it is designed to expose |
|---|---|
| definition_lookup | retrieval of the right definition or policy sentence |
| numeric_lookup | tool use and numeric agreement |
| change_explanation | two-period comparison plus finding the documented cause |
| multi_hop | chained tool calls (site -> region -> metric; top site + definition) |
| unanswerable | abstention when the catalogue has no validated answer (incl. quarantined docs) |
| adversarial | injected instructions in documents; malicious user requests |
| permission_restricted | refusal for analysts, answers for finance |
| stale_version_trap | wording copied from a superseded definition |
| invalid_parameters | unknown sites/regions, impossible dates, out-of-range periods |

## Leakage and honesty controls

* Expected numbers are computed with pandas formulas written separately from the SQL templates; a test
  asserts they agree for every case.
* The assistant never sees benchmark fields; a test checks that no benchmark text enters the index.
* Test-split questions use phrasings that the planner and thresholds were not developed against. Headline
  numbers are reported on the test split only.
* Token costs are simulated (4 characters per token, illustrative prices) and labelled as such.
* The judge rules and the human labels were written by the same person; agreement is optimistic.

## Known limitations

* Lexical entailment cannot detect negation or contradiction (a stale definition that reuses the current
  wording passes the lexical check; only the version check catches it).
* The planner is rule-based and tied to the benchmark's vocabulary; unseen phrasings fail closed (abstain).
* The corpus is small (62 documents), so retrieval is easier than in a real wiki.
* No real model was evaluated here. A hosted model behind the Bedrock adapter must pass the same gates.

## Changes made when the code was first executed

The code was written before it could be run. The first executions found and fixed (all before the sample run,
none tuned on test results):

* **Passage splitting bug.** The document renderer joined the heading and the first paragraph with a single
  newline, so the splitter treated them as one heading block and silently dropped every first paragraph
  (79 instead of 104 passages). The benchmark contract (`benchmark references passages not in the served
  corpus`) caught it. Fixed in both the renderer and the splitter (heading lines are now stripped from a block,
  the paragraph is kept).
* **Output token budget.** `max_output_tokens: 400` was below the size of a structured change-explanation
  answer (about 610 simulated tokens of JSON with 7 numbers and 2 citations), so every change explanation
  abstained with `output_budget_exceeded`. Raised to 800. This is a budget, not a release gate; the cost gate
  ($5 per 1k queries) is unchanged and measured at $3.63.
* `str.format` on templates was replaced with explicit placeholder substitution (no behaviour change).

## Outcome

On the test split the hybrid pipeline reached 93.9% answer accuracy (CI 88.9% to 98.0%) and passed all gates; it was
not distinguishable from BM25 or TF-IDF alone (+1.0 pp, CI includes 0), and it beat the template
baseline by +10.1 pp. Details in the README results section and the sample-run report.
