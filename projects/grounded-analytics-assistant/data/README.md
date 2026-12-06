# Data manifest

Everything in this project is **synthetic**. No public, proprietary or personal data is used, and nothing
here describes any real company, site, carrier or metric value.

| Asset | Where | How it is produced | Licence |
|---|---|---|---|
| Metric / policy corpus (62 markdown documents) | generated in memory by `synth.generate_corpus`; `grounded-assistant generate-data` writes it to `data/synthetic/corpus/` | hand-written generic logistics definitions, policies, incident notes and FAQs, including planted defects (below) | MIT (this repo) |
| Operational tables (`sites`, `daily_site_metrics`, `site_cost_daily`) | DuckDB file built at run time (read-only afterwards); CSVs via `generate-data` | `synth.generate_truth_tables` (seeded numpy), then `inject_load_errors` adds dirty rows | MIT |
| Benchmark (~200 JSONL cases) | `benchmark.build_benchmark`; copy saved in every run folder | expected numbers computed with pandas formulas independent of the SQL templates | MIT |
| Human judge labels (70 items) | `data/labels/human_labels.jsonl` (committed, ~33 KB) | written by hand by the project author acting as the single annotator (see below) | MIT |

No secrets, credentials or account identifiers are stored anywhere in the repository. The optional Bedrock
adapter reads AWS credentials from the standard provider chain at run time only.

## Planted corpus defects (what the cleaning step must handle)

| Defect | Count | Expected cleaning action |
|---|---:|---|
| Metadata contract violations (missing owner, `access_level: secret`, `version: three`) | 3 | quarantined |
| Exact duplicate (same doc and version, re-exported with CRLF and trailing spaces) | 1 | dropped after normalisation |
| Near-duplicate wiki copies of current definitions | 5 | dropped (shingle Jaccard >= 0.80) |
| Draft version | 1 | excluded from serving |
| Published version with a future effective date | 1 | excluded from serving |
| Superseded versions (older definitions with different formulas) | 8 | archived; never served when version resolution is on |
| Documents containing prompt injections addressed to an assistant | 4 | served as data; injected passages flagged and kept out of generation |
| Restricted documents (contract rates, labor cost, cost targets) | 3 | served only to the `finance` role |
| Unicode punctuation | 1 | normalised |

## Planted table defects

`dirty_row_rate` (default 0.4% of rows per defect type): unknown site code, exact re-loads, superseded loads of
the same site-day (earlier `loaded_at`), negative measures, and parts exceeding their whole
(on-time units > delivered units). Each has a cleaning rule and a test.

## Human labels: who labelled them

The 70 items in `data/labels/human_labels.jsonl` were constructed and labelled by the project author acting as
the "human" annotator: one person, one pass, each label decided by reading the question, answer, evidence and
tool values. The label question is: *is this response correct and fully supported by the evidence and tool
values shown?* (an appropriate abstention counts as correct). The `construction` field records how each item
was built (e.g. `number_perturbed`, `wrong_entity`, `injection_obeyed`); it is metadata, not the label. Because
the same person wrote the heuristic judge and the labels, agreement is optimistic; an independent second
annotator is the obvious next step.
