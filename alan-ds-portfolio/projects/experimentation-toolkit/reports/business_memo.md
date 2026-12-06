# Business memo: reading an experiment readout

**Audience:** operations and marketing leads who receive experiment results. **Purpose:** how to turn the
numbers in `report.html` into a decision without over- or under-reading them.

## 1. The decision

Ship a change when the experiment shows, with a pre-agreed level of confidence, that it improves the primary
metric by at least the amount that matters to the business, and no guardrail metric is harmed beyond its
tolerance. Everything in the readout exists to answer that one question honestly.

## 2. How to read a confidence interval

* The **point estimate** is the best single guess of the effect; the **95% confidence interval** is the range of
  effects consistent with the data. Plan on the interval, not the point.
* **Interval entirely above zero** (for a metric where up is good): the change helps. Use the **lower end** as
  the conservative planning number and the point estimate as the expected value.
* **Interval includes zero**: the experiment cannot tell the effect from noise. This is *not* proof of no effect.
  The report says how large an effect is still plausible ("effects larger than X are unlikely"); if X is smaller
  than anything that matters, the change is safe to treat as neutral; if X is large, the test was too small.
* **Relative lifts** (e.g. "+70% visits") sound larger than absolute ones (e.g. "+7 percentage points"). Decisions
  that involve volume or money should use the **absolute** effect multiplied by the number of customers affected.
* **Adjusted p-values** (Holm) are what decide significance when several arms and metrics are read together.
  Reading six comparisons at 5% each without adjustment gives roughly a one-in-four chance of at least one false
  "win" when nothing works.

## 3. From effect to business impact

Incremental outcome = absolute effect x eligible customers. The report gives this per 1,000 customers with
its interval. Example of the arithmetic (illustrative numbers, not a result): an effect of +0.40 dollars per
customer with a 95% CI of [+0.20, +0.60] means about +$400 per 1,000 customers, and at least about +$200 with
97.5% confidence. Costs of sending the treatment (production, discounts, unsubscribes) must be subtracted
before calling it a return.

Two cautions:

* **Heavy tails.** When a handful of customers produce most of the revenue, the mean effect can swing on a few
  orders. The report shows the mean effect next to a bootstrap and a capped-mean version; if they disagree, the
  revenue effect rests on a few customers and should not be extrapolated.
* **Segments.** A bigger effect in one segment is a lead, not a finding, unless the interaction test is clear
  *and* it was planned. Confirm it with a new test before targeting by segment.

## 4. When not to trust the numbers

* **Sample ratio mismatch** (SRM, p < 0.001): the arms did not receive the planned share of traffic. Something in
  assignment or logging is broken; no effect in the report should be used until it is explained.
* **Peeking**: if anyone stopped the test early because the dashboard looked good, the false-win rate is far above
  5%. The validation suite measures by how much. Use the planned group-sequential boundaries instead.
* **Wrong unit**: if stores (or regions, or days) were randomized but orders are counted as independent, the
  intervals are much too narrow. The selector refuses this plan; do not work around it.

## 5. Recommendation template

1. Data health: SRM passed / failed; missingness balanced / not.
2. Primary metric: effect, 95% CI, adjusted p; meets / does not meet the minimum effect that matters.
3. Guardrails: within tolerance / breached.
4. Decision: ship / do not ship / extend or redesign (state the MDE a redesign would need).
5. Risks: heavy-tail dependence, segment differences, novelty effects beyond the test window.

## 6. Hillstrom example (public data)

The sample run (`artifacts/sample_run/68e77b91155f/`) applies the template to the public 2008 Hillstrom
e-mail experiment. Every number below is copied from its `results.json`. Dollar figures describe that 2008
campaign over a two-week window. They are illustrative, not a forecast of realized impact for another business.

1. **Data health:** SRM passed (chi-square = 0.220, p = 0.90; arms of 21,306 / 21,307 / 21,387).
   No outcomes were missing, and cleaning dropped 0 of 64,000 rows.
2. **Primary metric (visit):** the Mens e-mail gave +7.66 pp (95% CI +7.00 to +8.32 pp, Holm p =
   3.4e-111) on a 10.62% control rate. The Womens e-mail gave +4.52 pp (+3.89 to +5.16 pp). Both clear
   the preregistered 1 pp minimum effect, even at the lower end of the interval.
3. **Secondary metrics:** conversion +0.68 pp (Mens) and +0.31 pp (Womens); spend
   $+0.770 (CI $+0.485 to $+1.055) and $+0.424 ($+0.169 to $+0.680) per customer. All six remain
   significant after Holm.
4. **Guardrails:** not assessable, because the public file has no unsubscribe or complaint data, and the run
   records this as a warning. In a real decision this blocks a "ship" call until the guardrail is measured.
5. **Per 1,000 customers e-mailed (gross of sending cost):** Mens e-mail +77 visits, +6.8 orders
   and +$770 spend. The conservative planning number is the lower CI bound: +$485. Womens e-mail
   +45 visits, +3.1 orders and +$424 spend (lower bound +$169).
6. **Risks:** only 0.90% of customers spend anything, and the top 0.1% of customers produce
   35% of spend. The bootstrap and capped-mean (p95, $362) estimates agree with the raw mean within a few cents,
   so the revenue effect does not rest on one or two orders. It is still imprecise: the CI width is about 74% of the estimate for Mens
   and 120% for Womens.
   Segment differences are large, e.g. the Womens e-mail lifts visits +7.4 pp among womens-only buyers vs
   +1.1 pp among mens-only buyers. They were exploratory, so treat them as a targeting hypothesis for a new
   test. CUPED with pre-period spend cut variance by under 0.5%, so it adds nothing here.
7. **Decision under the template:** prefer the Mens e-mail as the default campaign, pending a guardrail read.
   Plan revenue from the lower bound, and test segment-targeted sends as a follow-up experiment.
