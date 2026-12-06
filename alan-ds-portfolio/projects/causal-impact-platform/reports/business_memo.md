# Business memo: scheduling-policy rollout

**To:** operations leadership · **From:** analytics · **Status:** recommendation, not a decision

> Illustrative only. The station panel is synthetic and every dollar figure below is simulated. Nothing here is
> a realised saving or a forecast for any real network.

Figures come from the committed sample run `artifacts/sample_run/40df442fb660/results.json`.

## The question
Should the new station scheduling policy roll out to the stations that do not have it yet, and if so, which
ones first?

## Recommendation
**Roll out, starting with large stations, with a person approving each wave.** The trusted estimate is a cut of
**$0.185 per unit** (95% interval $0.169 to $0.202), about 17% of the adopters' pre-period cost of $1.10 per unit.
All three design checks pass and every cohort and size band clears the $0.02 practical threshold:

* Large stations: -$0.213 per unit (-$0.235 to -$0.191) → roll out.
* Small stations: -$0.116 per unit (-$0.142 to -$0.090) → roll out; the gain is about half the large-station one.
* Cohorts adopting in weeks 30 / 42 / 54: -$0.206 / -$0.182 / -$0.149 per unit; the effect grows with time on the
  policy, so later cohorts have simply had less time.

## Why we believe the number
* **The simple comparisons are wrong in predictable ways.** Comparing adopters before and after counts the
  network-wide cost trend and peak season as policy effect; comparing adopters with non-adopters counts the fact
  that bigger stations adopted first and were already cheaper. Both are shown next to the trusted estimate.
* **The trusted estimate** compares each adopting cohort's change in cost with the change at stations that never
  adopted, week by week. Before adoption the two groups moved together (pre-trend and placebo checks pass), which
  is the main condition for trusting it.
* **A second, independent method agrees or not** (doubly robust weighting on pre-period size and cost). Methods
  of this kind were tested on a real randomized e-mail experiment that we deliberately biased; see the
  scientific memo for how closely they recovered the experimental answer.

## Operational interpretation (simulated)
Simulated, illustrative arithmetic only. The 48 stations without the policy (38 small, 10 large) handle about
298,000 units a week in the simulator. Applying each size band's estimated effect to its volume gives roughly
**$43,000 per week** (about $35,000 to $50,000 using each band's interval limits; not a joint interval). Using the
overall ATT instead would say $55,000, which overstates it because the remaining stations are mostly small. This
assumes the effect transfers to stations that chose not to adopt, which is exactly what a randomized next wave
should test.

A real-data check of the method class: on the public Hillstrom e-mail experiment, deliberately biased so that a
naive comparison overstated the visit-rate lift by 3.8 points, doubly robust weighting cut that error by 77%.

## Risks
* A change that started at the same time as the policy (another launch, a staffing change) would be
  attributed to the policy. The placebo check catches some of this, not all.
* Stations that share labour or volume can affect each other; the analysis assumes they do not.
* Data quality: duplicate or mis-keyed labour records are removed by explicit, counted rules. A jump in those
  counts is a signal to fix the source before trusting a new run (see the runbook).

## Next steps
1. Roll out in the next adoption wave only where the per-group decision is `ROLL_OUT`; keep a set of
   not-yet-treated stations as comparison for the following wave.
2. Re-run weekly; hold the decision automatically if a design gate fails.
3. Before a network-wide rollout, run a randomized or stepped-wedge wave so the estimate no longer depends on
   parallel trends.
