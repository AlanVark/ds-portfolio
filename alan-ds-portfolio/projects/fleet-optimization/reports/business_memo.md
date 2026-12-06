# Business memo: daily fleet mix under uncertain demand

**To:** network planning lead  **From:** Alan Varkey  **Status:** model study on a synthetic network

> Every dollar figure below is a **simulated** model output on an illustrative six-zone network with made-up
> costs. It is not a measured or realised saving and says nothing about any real operation.

## Decision

How many large vans, small vans, EV vans and cargo bikes to base in each zone for tomorrow, when demand is
only known as a P50/P90 forecast, chargers and drivers are limited, and undelivered units have a cost.

## Recommendation

1. **Plan against the forecast distribution, not the median.** In the simulation, the plan sized to P50
   demand costs **$1,303/day more** in expected total cost (paired SE $15) than the scenario-based plan,
   because it misses 7.7% of volume (service 92.3% vs 98.0%).
2. **A P90-sized deterministic plan is a strong, simple fallback.** It is within **$27/day** (SE $3; 0.3%)
   of the scenario plan, using 2 more vehicles. The greedy P90 rule is $200/day (SE $5) worse. If the
   optimiser is unavailable, run the deterministic P90 plan (or the validated greedy fallback the service
   returns automatically, flagged as heuristic).
3. **Choose the service level explicitly.** The cost-service frontier from the run: $7,250/day of operating
   cost for 96.1% service, $7,740 for 98.0%, $8,381 for 99.4% and $8,606 for 99.6%. The last 1.6 points of
   service cost ~$870/day; that trade-off is a business decision, not a model output.
4. **Protect the EV-heavy plan against charger outages.** With 25% of chargers down, service of the
   recommended plan drops from 98.0% to 91.5%; 10% vehicle breakdowns drop it to 93.2%. Keep a small ICE
   reserve or a charger-repair SLA before increasing EV share.
5. **EV share is price sensitive.** At 0.7x the current EV fixed cost the optimal plan uses 12 EV units
   (10 vans); at 1.15x it uses 1, at 1.3x none. A lease negotiation is worth modelling before committing.

## What the routing check adds

The same team's tour construction (Solomon I1 + local search) reproduces the published optimal distance on the
three 25-customer Solomon instances and the best-known C101 (100 customers), and is 0.43% above the best-known
R101 (100 customers) with the same 19 vehicles. This supports using trip-level capacity in the fleet model but
does not prove that every zone's tours are optimal.

## Risks

* Forecast calibration: if P90s are too narrow, the scenario plan under-buys capacity. Monitor realised
  demand against forecast quantiles (coverage of the P90) and re-plan when it drifts.
* The $12/unit penalty drives the plan; agree it with customer-service owners.
* Breakdowns and charger outages are not optimised for (only stress-tested).

## Next steps

1. Calibrate costs and trip rates with a historical week; replace the synthetic network.
2. Backtest: plan each past day with the forecast available then, score against realised demand.
3. Add a breakdown / charger-outage scenario dimension to the optimisation (two-stage with reserve vehicles).
4. Pilot as a planner-facing recommendation with mandatory approval; compare against the current plan.
