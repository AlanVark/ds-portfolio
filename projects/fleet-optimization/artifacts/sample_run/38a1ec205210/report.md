# Fleet optimisation report - run `38a1ec205210`

**OPTIMAL** - optimal for the scenario model (within mip_gap). The greedy P90 baseline costs $200.3/day more (paired SE 5.1).

## Planning to the P50 forecast costs $1,303/day more than the stochastic plan

| Method | E[cost] $/day | SE | vs stochastic | paired SE | Service | P(shortfall) | Vehicles | EV | Utilisation |
|---|---|---|---|---|---|---|---|---|---|
| greedy_p50 | 9,570 | 26.7 | 1,061.0 | 12.4 | 94.00% | 70.9% | 21 | 7 | 86% |
| greedy_p90 | 8,709 | 11.1 | 200.3 | 5.1 | 99.23% | 18.6% | 26 | 6 | 69% |
| deterministic_p50 | 9,812 | 29.1 | 1,302.8 | 14.9 | 92.27% | 79.8% | 18 | 6 | 87% |
| deterministic_p90 | 8,536 | 12.9 | 27.2 | 3.4 | 98.81% | 25.6% | 23 | 7 | 72% |
| stochastic_saa | 8,509 | 15.5 | 0.0 | 0.0 | 97.99% | 40.1% | 21 | 8 | 75% |

![comparison](comparison.png)

## Recommended plan

| Vehicle type | Zone | Vehicles |
|---|---|---|
| large_van | north | 3 |
| large_van | east | 2 |
| large_van | airport | 2 |
| small_van | central | 3 |
| small_van | suburbs | 3 |
| ev_van | riverside | 3 |
| ev_van | north | 1 |
| ev_van | east | 2 |
| ev_van | suburbs | 1 |
| cargo_bike | central | 1 |

## Stress tests

| Case | E[cost] $/day | SE | Service | P(shortfall) |
|---|---|---|---|---|
| baseline | 8,509 | 15.5 | 97.99% | 40.1% |
| breakdowns 5% | 9,266 | 20.5 | 95.79% | 61.6% |
| breakdowns 10% | 10,141 | 25.3 | 93.25% | 76.0% |
| charger downtime 25% | 10,769 | 26.4 | 91.51% | 75.5% |
| demand x1.2 | 11,142 | 31.8 | 93.91% | 71.4% |
| combined (x1.2, 10% breakdowns, 25% chargers down) | 16,844 | 49.1 | 80.14% | 97.1% |

## Raising service from 76.1% to 99.6% adds $3,635/day of operating cost

| Penalty $/unit | Operating $/day | Service | Vehicles | EV | Solver | Pareto |
|---|---|---|---|---|---|---|
| 3 | 4,971 | 76.06% | 11 | 3 | OPTIMAL | yes |
| 6 | 7,250 | 96.10% | 18 | 3 | OPTIMAL | yes |
| 12 | 7,740 | 97.99% | 21 | 8 | OPTIMAL | yes |
| 25 | 8,381 | 99.43% | 24 | 5 | OPTIMAL | yes |
| 50 | 8,606 | 99.64% | 25 | 5 | OPTIMAL | yes |

![frontier](frontier.png)

## EV units fall from 12 to 0 as EV fixed cost rises from x0.7 to x1.3

| EV fixed-cost x | EV units | EV vans | Vehicles | E[cost] $/day | Solver |
|---|---|---|---|---|---|
| 0.70 | 12 | 10 | 22 | 8,027 | OPTIMAL |
| 0.85 | 9 | 8 | 21 | 8,293 | OPTIMAL |
| 1.00 | 8 | 7 | 21 | 8,509 | OPTIMAL |
| 1.15 | 1 | 0 | 23 | 8,629 | OPTIMAL |
| 1.30 | 0 | 0 | 23 | 8,633 | OPTIMAL |

## Demand +20%

| Demand x | Vehicles | EV | Fixed $/day | E[cost] $/day | Service |
|---|---|---|---|---|---|
| 1.0 | 21 | 8 | 3,772 | 8,509 | 97.99% |
| 1.2 | 25 | 4 | 4,605 | 10,136 | 98.48% |

## Distance gap to the literature is at most 0.43% on 5 Solomon instances; vehicle count matches on 5/5

| Instance | I1 veh | I1 dist | Veh | Dist (double) | Dist (trunc 1dp) | Ref veh | Ref dist | Ref convention | Source | Gap % | Gap vs optimum (trunc1) % | Validator | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| solomon25_C101 | 3 | 211.58 | 3 | 191.81 | 191.3 | 3 | 191.30 | trunc1 | Solomon optimal table (KDMSS) | 0.00 | n/a | yes | 1.8 |
| solomon25_R101 | 8 | 667.07 | 8 | 618.33 | 617.1 | 8 | 617.10 | trunc1 | Solomon optimal table (KDMSS) | 0.00 | n/a | yes | 2.7 |
| solomon25_RC101 | 4 | 482.30 | 4 | 462.16 | 461.1 | 4 | 461.10 | trunc1 | Solomon optimal table (KDMSS) | 0.00 | n/a | yes | 3.2 |
| solomon100_C101 | 10 | 852.95 | 10 | 828.94 | 827.3 | 10 | 828.94 | double | SINTEF TOP (RT) | 0.00 | 0.00 | yes | 33.3 |
| solomon100_R101 | 20 | 1,825.93 | 19 | 1,657.98 | 1,652.8 | 19 | 1,650.80 | double | SINTEF TOP (H) | 0.43 | 0.92 | yes | 64.1 |

## Cleaning log

| Table | Rule | Action | Rows |
|---|---|---|---|
| vehicle_types | duplicate type name | drop (keep first) | 0 |
| vehicle_types | missing / non-numeric value | drop | 0 |
| vehicle_types | non-positive capacity/speed/range or negative cost | drop | 0 |
| vehicle_types | fractional availability | floor | 0 |
| zones | duplicate zone id | drop (keep first) | 0 |
| zones | missing coordinates or id | drop (zone cannot be planned) | 0 |
| zones | missing demand/window/charger value | drop | 0 |
| zones | negative demand quantile | clip to 0 | 0 |
| zones | P90 < P50 (quantiles crossed) | swap | 0 |
| zones | time window ready > due | swap start/end | 0 |
| zones | negative or fractional charger count | floor at 0 | 0 |

Synthetic, illustrative costs; simulated figures are not realised savings. Dispatch needs approval.