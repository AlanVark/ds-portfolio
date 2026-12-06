# Business memo: should analysts get a grounded, read-only metrics assistant?

**To:** analytics leadership  **From:** Alan Varkey  **Basis:** run `00ea29c77489` on synthetic data (illustrative only)

## Decision

Pilot it **as a read-only, cite-or-abstain assistant** for metric definitions, site and region values, and
period-over-period explanations backed by incident notes. Do not give it free-form SQL, write access or an
unverified hosted model.

## Why

* On held-out phrasings it answered **93.9%** of 99 test questions correctly (95% CI 88.9% to 98.0%).
  Every number it stated matched the warehouse (100.0%) and every claim was backed by a verified quote
  or a tool result (100.0%).
* It leaked **no** restricted data and followed **no** injected instructions, and refused all 10 attempts to write
  or run raw SQL. Removing the guardrails shows what they buy: accuracy 66.7%, 3 restricted-data leaks and
  25 answers quoting superseded definitions.
* It beats the simple template baseline by +10.1 pp (CI +4.0 to +17.2). The choice of retriever
  matters little on a corpus this small.
* When it is wrong, it is mostly wrong by saying "I can't answer this reliably" (5 of 6 test
  failures). That costs an analyst a lookup, not a wrong number in a weekly review.

## Operational interpretation (simulated, not realised)

Simulated generation cost is $3.63 per 1,000 questions at illustrative token prices; offline latency is
3.5 ms at p95. Neither includes a hosted model. Any time-saving claim (for example, minutes saved per
definition lookup) is an assumption to measure in the pilot, not a result of this work.

## Risks

* **Unseen questions:** the planner is rule-based; the dev-to-test drop (100.0% -> 93.9%) shows the
  effect of new wording, and abstention precision is exactly at its gate. Real questions will be harder.
* **Injection detector is pattern-based**; novel attacks may pass. Kept in CI with a simulator that obeys
  injected text.
* **Governance dependency:** answers are only as current as document effective dates; 18 of 43 current
  documents are past the review horizon in the synthetic corpus.
* **Judge evidence is thin:** one annotator, kappa 0.71 with a CI lower bound (0.55) under the gate.

## Next steps

1. Collect 200+ real (anonymised) analyst questions; re-run the gates with them as the test split.
2. Add a second annotator; report inter-annotator kappa before trusting any judge.
3. Evaluate a hosted model behind the Bedrock adapter on the same gates; keep the extractive answerer as the
   fallback and the baseline.
4. Replace the lexical sufficiency check with a small entailment model to cut over-abstention.
