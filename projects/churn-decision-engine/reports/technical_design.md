# Technical design: churn risk vs retention uplift under a budget

## 1. Problem framing
**Decision.** Each month a retention team can send a limited number of offers (default 500). Which active
customers should get one?

Two different questions hide inside that decision:

1. *Who is likely to stop buying?* A prediction problem with a label we can observe in history
   (no order in the next 90 days). Answered on UCI Online Retail II.
2. *Who will change their behaviour because of the offer?* A causal question about the effect of an
   intervention, tau(x) = P(stay | offer, x) - P(stay | no offer, x). It cannot be learned from the retail
   log, because nobody in it received an offer. It needs randomized data. Hillstrom's email experiment is used
   to show the method and the size of the gap between the two rankings, not to estimate the retail save rate.

The engine therefore ships a calibrated risk ranking, a value-weighted *proposal* that a person approves, and
a holdout inside every wave so that the retail uplift is measured from the first wave on.

## 2. Data and cleaning
Online Retail II is two Excel sheets that overlap for 2010-12-01..2010-12-09. Cleaning is one explicit
function (`cleaning.clean_transactions`) returning `(purchases, returns, log)`; every rule is counted:

| Rule | Decision | Why |
|---|---|---|
| sheet overlap | drop later-sheet rows dated inside the earlier sheet's range; verify they are identical copies | otherwise 22,523 rows are double-counted |
| exact duplicates | drop, keep first | 11,812 repeated lines after the overlap is removed |
| cancellations (`C` invoices) | move to a returns table | they feed the return-rate feature; they are not purchases |
| `A` invoices | drop | bad-debt accounting adjustments |
| non-product StockCodes | drop: POST, DOT, M/m, C2, C3, D, S, B, BANK CHARGES, ADJUST, ADJUST2, AMAZONFEE, PADS, CRUK, GIFT, `^TEST`, `^gift_0001` | postage, fees, manual lines, samples, discounts, charity, vouchers are not product demand |
| quantity <= 0 (non-cancellation) | drop | stock write-offs without a customer |
| price <= 0 | drop | free samples, write-offs |
| quantity > 10,000 on one line | drop | keying errors such as the 80,995- and 74,215-unit lines that were cancelled the same day |
| missing customer id | exclude from customer modelling, count rows and value | 226,761 rows (21% of the raw file); guest checkouts cannot be followed over time |
| country names | EIRE->Ireland, RSA->South Africa, USA->United States, Unspecified/European Community->Unknown, Korea->South Korea | consistent categories |
| customer id | salted SHA-256, raw id dropped | no PII in features, artifacts, API or logs |

Product codes with letters (e.g. `85123A`, `DCGS0058`) are real products and kept (tested).

## 3. Labels, snapshots and features
* Monthly as-of dates from 2010-03-01. Population at date t: customers with an order in [t-365d, t).
* Label: `churned = 1` if no invoice in [t, t+90d). A snapshot is used only if t+90d <= data end
  (2011-12-10), so every label is fully observed ("label maturity"). This gives 19 mature snapshots.
* Features use only invoices and returns dated strictly before t: recency, tenure (capped at 365 days,
  see 6), lifetime/90d/365d order counts, 90d/365d/previous-90d spend, spend trend, average basket,
  mean and std of inter-purchase days, recency relative to the customer's own rhythm, single-purchase flag,
  product variety, lines per order, 365-day return rate, Q4 spend share, month of the snapshot, and top-6
  countries one-hot plus `country_other`. Unseen countries map to `country_other` and are counted.
* Leakage tests: a record injected after t leaves every feature unchanged, one injected before t changes
  them; ids, labels and `next_purchase_days` are rejected by the feature contract; the label window is
  half-open (an order exactly at t+90d counts as churn).

## 4. Split
Temporal, with purging: test = the last 4 mature snapshots (2011-06..09); calibration = the last 2 snapshots
whose label window closes before the first test date (2011-02, 2011-03); fit = snapshots whose window closes
before the first calibration date (2010-03..11). 2010-12, 2011-01, 2011-04 and 2011-05 are purged because
their labels would look into the next block. 73% of test rows belong to customers already seen in fit
snapshots, so a customer-grouped variant also trains on 70% of customers and tests on the other 30% only.

## 5. Models and why
| Model | Implementation | Role |
|---|---|---|
| Recency rule | rank by days since last order (1-feature logistic for probabilities) | the baseline a planner would use |
| L2 logistic regression | Newton/IRLS with step halving, standardised features, unpenalised intercept | transparent, exact SHAP |
| Random forest | bootstrap + per-node feature subsampling over histogram regression trees (Gini-equivalent) | robust non-linear |
| Histogram GBM | Newton leaves G/(H+lambda), quantile bins, row subsampling | strongest ranking |

All are numpy, deterministic given the seed, and serialised as json + npz (no pickle; sha256-verified).
Class imbalance: balanced weights. Weights distort probabilities, so the champion is recalibrated.
Champion = best PR-AUC on the calibration snapshots (never test). Calibration: Platt vs isotonic (PAV),
chosen by 2-fold, customer-grouped cross-fitted Brier on the calibration snapshots.

Rejected alternatives: SMOTE (synthetic customers with impossible histories); survival models
(better for "when", but the decision is a 90-day window and labels are simple); deep sequence models
(36k invoices, small gain, no explainability); sklearn/LightGBM in core (not available in the build
sandbox; used only as CI cross-checks).

## 6. Things the data forces
* **Seasonality.** Base churn moves from 38% (2010-03) to 67% (2010-12/2011-01) and 50% (2011-09) because a
  90-day window that ends before the Q4 peak looks like churn. The calibrator (fit on Feb-Mar 2011) is
  well calibrated for June (ECE 0.028) and over-predicts by September (ECE 0.125). Monthly recalibration on
  the newest mature snapshot is in the runbook.
* **Left-censored history.** Data starts 2009-12-01, so 2010 training snapshots cannot see tenure above
  a year. Tenure is capped at 365 days; lifetime counts and inter-purchase statistics still drift (PSI alerts
  in the scoring cohort). This is structural and expected to fade as history accumulates.
* **Value vs risk.** The highest-risk customers are mostly one-order, low-spend buyers. Ranking by risk alone
  is worse than random on the illustrative value curve; the policy ranks by risk x value.

## 7. Explainability
Exact linear SHAP for the logistic model (phi_j = beta_j (x_j - E[x_j])). For the GBM (and the RF champion),
a permutation-sampling Shapley estimator (Strumbelj & Kononenko) on the log-odds margin with a 100-row
background cycled evenly; efficiency holds to machine precision by construction, and a unit test checks it
returns the exact components of a model with known additive structure (a boosted-stump GBM). Reason codes
are the top 3 positive contributions per selected customer (calendar features excluded). SHAP describes the
model, not causes: "irregular ordering" raising the score does not mean an offer fixes irregular ordering.

## 8. Uplift (Hillstrom)
Mens E-Mail vs No E-Mail, outcome = visit, 50/50 randomized holdout stratified by arm. T-learner and X-learner
with shallow GBMs (depth 2, 60 trees, min leaf 500; four settings were tried on the holdout during development,
all gave the same qualitative result: risk targeting clearly below random, uplift learners at or slightly above
random). "Risk" on Hillstrom = 1 - predicted visit probability without email. Evaluation: Qini curves,
incremental visits per 1,000 contacted at a 20% budget with stratified bootstrap CIs, paired difference vs risk
targeting, rank correlation of the two scores, and measured uplift by risk decile.

## 9. Experiment design
Offer vs holdout inside the selected group (80/20), two-sided two-proportion z-test, alpha 0.05, power 0.8,
relative MDE 10% of the selected group's churn rate (observed on test rows the policy would pick). Analytic
sample size, power of one wave, minimum detectable effect of one wave, SRM check and guardrails
(cost per incremental retained customer, margin erosion, unsubscribe/complaints, spillover, selection by
country group).

## 10. Production pieces
Batch feature table, model registry (`models/registry.json` + json/npz per model + calibrator), scoring CLI
that reproduces the pipeline's scores exactly, budget-constrained recommendation with deterministic
holdout assignment and mandatory approval, PSI drift on features and score, unknown-category rate,
staleness, read-only FastAPI.
