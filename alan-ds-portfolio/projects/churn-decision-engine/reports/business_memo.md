# Business memo: who should get a retention offer?

**To:** retention / CRM lead. **From:** Alan Varkey. **Run:** `bbf7069213f7` (public data, Dec 2011 scoring date).

## Decision
Each month we can send about 500 offers. The question is which customers get them. The usual approach is
to send them to the customers most likely to churn. This memo says that approach answers the wrong question.

## What we found (measured)
1. **We can rank who is likely to lapse, clearly better than the recency rule.** On four held-out months
   (Jun-Sep 2011), the calibrated model reaches ROC-AUC 0.784 vs 0.728 for "days since last order"
   (difference +0.057, 95% CI +0.048 to +0.065). Among the top 10% it flags, 87.6% did lapse, vs 79.5% for the
   recency rule.
2. **Probabilities shift with the season.** The model is well calibrated in June (predicted 64%, observed 63%)
   but over-predicts in September (63% vs 50%), when customers come back for the Q4 peak. Probabilities
   must be recalibrated each month before they feed budgets.
3. **The most likely churners are mostly small, one-order buyers.** Ranking by risk alone and putting
   illustrative economics on it does worse than picking customers at random (next section).
4. **Being at risk is not the same as being persuadable.** In a public randomized email test (Hillstrom,
   42,613 customers, a different retailer), the email added 7.6 visits per 100 customers on average. If we
   email the 20% least likely to visit anyway (the "at risk" group), we get **51 extra visits per 1,000
   emails** (95% CI 38-67). Random targeting gives 84 (64-106) and uplift-model targeting gives 95 (71-119).
   That is 42 more per 1,000 than risk targeting (CI 16-71). The two rankings barely overlap: only 3% of the
   top-20% customers are the same, and the rank correlation is -0.10.
   The uplift models were **not** clearly better than random here (overlapping CIs). Effects in this test
   vary little between customers. The robust lesson is the negative one: do not target by risk.

## Illustrative economics (assumptions, not results)
We assume a 10% save rate, a GBP 5 offer cost and 25% margin on the last 12 months of spend. **None of these
were measured.** Under those assumptions, on the test months, targeting the top 12% gives:

| Ranking | Illustrative net value |
|---|---:|
| P(churn) x customer value (proposed policy) | GBP 67,148 |
| Random | GBP 14,010 |
| Recency rule | GBP 6,190 |
| P(churn) only | GBP 1,088 |

These figures only show that a ranking needs a value term. They are not forecast savings. The real save
rate, and whether it differs between high- and low-risk customers, is exactly what we do not know.

## Recommendation
1. Use the proposed wave (Dec 2011 scoring): 500 customers ranked by calibrated risk x value. 392 get the
   offer and 108 are a random **holdout** that gets nothing. The wave stays `PENDING_HUMAN_APPROVAL` until
   a named person signs it off.
2. Treat every wave as an experiment. Churn among the customers this policy picks is about 37%. To detect
   a 10% relative reduction (37.1% -> 33.4%) at 80% power we need about 8,100 customers (6,477 offer /
   1,619 holdout). One 500-customer wave has 11% power and can only detect a 38% reduction. So either pool
   about 17 monthly waves before reading the result, or run a larger one-off test. Do not read single waves.
3. Once enough waves are pooled, fit an uplift model on our own offer/holdout data and switch the ranking
   from "risk x value" to "uplift x value".
4. Review the selection-rate table before approving. Non-UK customers are selected at 26% vs 10% for UK
   customers, because they are bigger accounts and not because they are riskier. Decide whether that is
   acceptable or cap selection per group.

## Risks
* Offers to customers who would have stayed anyway are pure cost. That is the risk-vs-uplift gap above.
* Discount habituation: guardrails cover margin per order and complaint/unsubscribe rates.
* The feature history is short (data starts Dec 2009), so tenure-type features drift and the model must be
  retrained as history grows.
* Guest checkouts (21% of raw rows) cannot be targeted at all.

## Next steps
Approve the first wave with holdout. Set up the monthly recalibration. Agree the guardrail thresholds with
finance. Decide on per-country selection caps.
