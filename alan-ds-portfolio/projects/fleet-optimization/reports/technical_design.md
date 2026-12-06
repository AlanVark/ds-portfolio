# Technical design: fleet mix optimisation and routing validation

## 1. Problem framing

**Decision.** Each planning day, how many vehicles of each type (large van, small van, EV van, cargo bike) to
base in each delivery zone, before demand is known. **Objective.** Minimise expected fixed + variable cost plus
a penalty per undelivered unit. **Hard rules.** Vehicle availability, driver pool, overnight charger hours,
route coverage (every zone with demand gets a vehicle), vehicle capacity, EV range, delivery windows, access
(bikes only reach inner zones). **Uncertainty.** Demand per zone, given as P50/P90 forecasts; vehicle
breakdowns and charger outages are stress-tested, not optimised.

**Prediction vs optimisation.** A forecast answers *what will demand be?* and is judged by accuracy and
calibration. The optimiser answers *what should we commit to, given that we do not know?* and is judged by
cost and service on outcomes it did not see. The two connect through the scenarios: the P50/P90 forecasts
define a demand distribution; the plan is chosen against the whole distribution, so a wider P90 buys
capacity, a biased P50 shifts the plan. Planning to a single point forecast throws that information away;
this run measures what that costs (deterministic P50 plan: +$1,303/day expected, paired SE 14.9).

## 2. Assumptions (and where they live)

| Assumption | Where | Risk if wrong |
|---|---|---|
| Lognormal demand matching P50/P90, one common network factor (rho = 0.5) | `scenarios.py`, config | tail too thin/thick -> over/under capacity; check forecast calibration |
| Unmet units cost $12 each | `model.penalty_per_unit` | the frontier shows the plan for $3-$50 |
| Trip-equivalents: capacity per vehicle-day = capacity x trips/day, partial trips cost pro rata | `data.build_instance` | understates cost of small residual loads; real tours validated on Solomon |
| Delivery windows and range limit trips/day (floor), not the order of stops | `data.build_instance` | the routing part checks windows stop by stop |
| EV charging must fit in a 10 h overnight window on zone chargers | `model.charger_window_hours` | daytime top-ups would relax the charging rows |
| Costs, capacities and the network are illustrative synthetic inputs | `data.sample_network` | all $ figures are simulated, not measured |

## 3. Method choice

| Component | Chosen | Alternatives considered | Why |
|---|---|---|---|
| LP engine | own dense two-phase simplex, Dantzig pricing with automatic Bland fallback after 50 degenerate pivots, Bland available | revised simplex with LU updates; interior point; HiGHS | dense tableau is short and auditable at this size; tests check it against vertex enumeration, Beale's cycling example and (in CI) `scipy.optimize.linprog` |
| Integer search | best-first branch-and-bound, most-fractional branching, rounding heuristic, node + time limits, lazy-cut hook | depth-first; strong branching; OR-Tools CP-SAT | best-first gives a monotone global bound for honest gaps; lazy hook enables single-tree Benders |
| Stochastic model | two-stage SAA solved by multi-cut L-shaped (Benders) branch-and-cut with exact duals from the greedy recourse | extensive form (kept for cross-check); chance constraints via scenario binaries | extensive form with 500 scenarios has 12,519 columns (19 x-pairs + 500 x (19 + 6)) in a dense tableau; the Benders master has 25 columns |
| Scenarios | Latin hypercube (500) in-sample, independent Monte Carlo (20,000) out-of-sample | plain MC in-sample; moment matching | LHS cuts SAA variance; separate test scenarios keep the reported cost honest |
| Baselines | greedy (P50, P90 targets), deterministic MILP at P50 / P90 | — | "always compare against a simple baseline"; deterministic P90 is the strongest simple rule here |
| Routing | Solomon I1 multi-start, local search (route elimination, relocate, 2-opt*, exchange), ruin-and-recreate | OR-Tools routing; ALNS; exact branch-and-price | classical, explainable, and on these instances matches published optima |

Rejected: chance constraints (`P(no shortfall) >= 1 - eps`) via one binary per scenario: with 500 scenarios
it adds 500 big-M binaries and the bound becomes weak; the penalty sweep traces the same cost-service
trade-off as an explicit frontier.

## 4. Production flow

```
input tables (CSV / API JSON)
  -> cleaning (logged per rule) -> data contract (exit 2) -> feasibility pre-check (refuse, exit 3 / HTTP 422)
  -> scenario builder (scenario_id = hash of quantiles, seed, sampler)
  -> solver with time + node limit (Benders; extensive form for hard demand)
  -> independent plan validator (first-stage rules re-checked from the instance, not from the MILP rows)
  -> status: OPTIMAL | FEASIBLE_TIMEOUT (gap shown, "NOT proven optimal") | FALLBACK_HEURISTIC (validated greedy)
  -> recommendation + alternatives (greedy P90/P50), objective breakdown, constraint slack, assumptions
  -> human approval note (no dispatch)
```

`is_optimal` is true only when the solver exhausted its tree within `mip_gap` **and** the validator passes;
`test_timeout_is_never_presented_as_optimal` and `test_invalid_solver_plan_is_discarded_for_flagged_fallback`
enforce this.

## 5. Routing validation (Solomon VRPTW)

Data contract: unique ids 0..n with depot 0, demand <= capacity, ready <= due, each customer reachable from the
depot inside its window with time to return. Distance: Euclidean, travel time = distance. The search runs in
double precision; every solution is re-scored under both conventions by an independent validator, and gaps are
taken against the reference *under its own convention* (published optima: arcs truncated to one decimal,
distance minimisation; SINTEF best-known: double precision, vehicles first). A best-known hierarchical value is
only compared on distance when the vehicle count matches (`comparable` flag).

## 6. Limits of this design

* Single day, single depot per zone; no inter-zone rebalancing during the day, no multi-day fleet contracts.
* The penalty is a modelling choice; the frontier, not the single plan, is the decision aid.
* SAA optimum is optimal for 500 sampled scenarios, not for the true distribution; the held-out cost estimates
  the true cost (MC SE reported) but the gap to the true optimum is not bounded here.
* The dense simplex scales to a few hundred rows; larger networks should use the scipy/HiGHS adapter.
