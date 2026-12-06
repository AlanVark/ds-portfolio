# Business memo: cost per package, 4 weeks to 7 Nov 2026 vs the prior 4 weeks

*Simulated data. Every number below comes from sample run `b9282c1c561e`. The dollar figures are illustrative:
they describe the simulator and are not realised savings or costs of any real operation.*

## Decision
Cost per package rose and the review wants to know whether operations got less efficient, and which
intervention to test first.

## What happened
* Cost per package rose **+4.8%, from 2.354 to 2.467 $/pkg** (95% CI for the change +0.104 to +0.124).
* **It is mostly mix, not efficiency.** Volume moved toward rural and same-day routes, which cost 3.8 and 4.9
  $/pkg against 1.6 for urban. That alone added **+0.140 $/pkg**.
* **Like-for-like, costs fell.** Every route type got cheaper (-0.019 to -0.074 $/pkg). At the old route mix,
  cost per package would have fallen **1.1%**. Reporting the headline without this would send the review after
  an efficiency problem that, network-wide, does not exist.
* Inside that improvement are two opposing moves:
  * Labor cost per package fell at the 9 sites without the sort-process change (-0.061 $/pkg). Nothing in the data explains
    it, so it is an **accounting contribution, not a result anyone can claim yet**.
  * The new sort process at S03 and S08 **raised cost**. Compared with 9 similar sites, it added +7.4% to those
    sites' cost, **+0.032 $/pkg on the network metric** (CI +0.030 to +0.035). It passed a placebo check on the
    prior weeks, and no other pair of sites shows an effect this large (p = 0.018). This is the only
    **causal** estimate in the review, and it still assumes the two groups would otherwise have moved together.
* Fuel repricing added +0.020 $/pkg. It applied to every site, so there is no comparison group and the job can
  only report it as an accounting contribution.
* The apparent fleet saving at S05 is an **accounting reclass**: on 7 days about $15.6k of fleet cost was booked
  as "other". The total did not change. Under the old metric definition (v1, without "other") it would have
  looked like a saving.
* Data quality: 162 duplicate rows and 102 superseded versions were removed, and 5,353 batch records were
  re-dated from UTC to local business dates. Site S12 was excluded because its feed is missing 6 days. None of
  this explains the rise: after cleaning, the change is still +0.113.

## Recommendation: what to verify first, and how
1. **Switchback test of the new sort process (first).** It is the only driver with a causal design, it is
   controllable, and it can be reversed. Alternate the old and new process by week at S03 and S08 for 4 weeks
   and leave the comparison sites unchanged. Measure labor cost per package at constant route mix. Keep the new
   process only if its cost interval excludes the old process's cost, or if it brings a service benefit that is
   worth the cost. Illustrative size if the estimate holds: 0.032 $/pkg x 3.53 M packages, about $114k per 4
   weeks (simulated).
2. **Explain the labor productivity gain before crediting anyone.** It is large (-0.061 $/pkg) and has no
   design. If a practice is found, roll it out in at least 3 staggered waves so the next review has a
   comparison group.
3. **Re-forecast at the new route mix.** The mix shift is demand, not inefficiency. Update the cost per package
   plan for the costlier mix and review surcharges on rural and same-day routes.
4. **Audit the fuel repricing against invoices.** With no comparison group, an invoice check (price x volume) is
   the only way to verify it.
5. **Ask finance to confirm the S05 reclass** and report bucket trends net of it.

## Risks and caveats
* All decompositions except the DiD are accounting: they add up, but they are not causes.
* The DiD assumes parallel trends; with 11 sites the permutation test cannot give a p-value below 1/55.
* Intervals come from a day-level bootstrap that ignores correlation between days, so they are probably a
  little narrow.
* An early snapshot (the morning after the period closed) would have shown +0.111 instead of +0.113, because
  22 rows were still in transit. Read the job's output only for a settled snapshot.

## Next steps
Schedule the weekly run (RUNBOOK), add a staggered-rollout field to the policy-event register so future
changes get a design by default, and set the review to open on the rate at constant mix whenever the job
flags a Simpson reversal.
