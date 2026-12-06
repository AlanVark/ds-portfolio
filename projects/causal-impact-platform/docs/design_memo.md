# Design memo: estimating the effect of a staggered scheduling-policy rollout

> This is the original DiD design note. The full write-up with the cross-sectional estimators, the
> Hillstrom validation, sensitivity analysis and the rollout recommendation is
> [reports/scientific_memo.md](../reports/scientific_memo.md).

## Decision
Roll the policy out to the remaining stations, to a subset, or not at all. The estimate informs a person;
it does not trigger the rollout.

## Estimand
ATT: the average effect on cost per unit for stations that adopted, over their post-adoption weeks,
aggregated across cohorts by cohort size. The event study reports the same effect by weeks since adoption.

## Causal structure

```mermaid
flowchart LR
  Size[Station size] -->|selects early adoption| Treat[Policy adoption]
  Size -->|lowers baseline cost| Cost[Cost per unit]
  Season[Season and peak] --> Cost
  Trend[Network-wide trend] --> Cost
  Treat -->|effect grows with exposure| Cost
```

Size affects both adoption and cost levels. Station fixed effects remove the level difference. The design
fails if size (or anything else) affects the *trend* of cost differently for adopters.

## Identification assumptions
1. Parallel trends: without the policy, adopting and comparison stations would have had the same change in
   cost per unit from week g-1 to week t.
2. No anticipation before the adoption week.
3. No interference: one station's adoption does not change another station's cost.
4. Stable cohort composition: a station's adoption date does not change after the fact.

## How each assumption is checked
* Parallel trends: joint pre-trend test, event-study plot, linear-trend sensitivity with a breakdown slope.
* No anticipation: placebo adoption moved `placebo_shift` weeks earlier.
* Interference: not testable here; listed as a limitation.
* Stable cohorts: data contract rejects a treatment date that changes within a station.

## Why the simple approaches fail on this data
* Pre/post on adopters counts the network-wide downward trend and the peak-season spike as effect.
* Two-way fixed effects compares late adopters with stations that adopted earlier and are still changing,
  which pulls the estimate toward zero when effects grow over time.
