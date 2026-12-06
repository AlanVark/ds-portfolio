# Design memo: why a scenario MILP, and why validate routing separately

## Decision
Base vehicles by type and zone for one day before demand is known. A planner approves the plan.

## Structure

```mermaid
flowchart LR
  F[Forecast P50/P90 per zone] --> S[Scenario builder]
  S --> M[Two-stage MILP: x = vehicles per type-zone]
  T[Vehicle types, chargers, drivers, windows] --> M
  M --> V[Independent validator]
  V --> R[Recommendation + alternatives + slack]
  R --> H[Human approval]
  B[Solomon VRPTW benchmark] --> RT[I1 + local search + validator]
  RT -.evidence that trip-level capacity is achievable.-> M
```

## Key choices
1. **Uncertainty in the objective, not in a buffer.** Planning to a quantile is a buffer chosen by hand; the
   scenario model chooses it by cost. Measured on held-out scenarios, the P50 plan costs $1,303/day more;
   the P90 plan is close (+$27/day).
2. **Exact where cheap, heuristic where honest.** The fleet MILP is solved to proven optimality (status
   reported); routing uses heuristics, compared with published optima and best-known values.
3. **Never present a limited search as optimal.** The status is derived from the search, and the plan is
   re-validated by code that does not share the MILP's constraint rows.

## Identification of "good"
A plan is better only if it is cheaper on demand outcomes it was not optimised on (independent Monte Carlo
test set, common random numbers, paired standard errors).

See `reports/formulation.md` and `reports/technical_design.md` for the full model and alternatives.
