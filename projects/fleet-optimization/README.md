# Fleet mix optimisation and scenario simulator (with VRPTW routing validation)

**Decision this supports:** how many vehicles of each type (large van, small van, EV van, cargo bike) to base
in each delivery zone tomorrow, when demand is only known as a P50/P90 forecast, chargers and drivers are
limited and undelivered volume has a cost. The service returns a validated plan, its solver status and gap,
alternatives, constraint slack and assumptions. **A planner approves every plan; nothing is dispatched.**

> The fleet network and all costs are synthetic and illustrative. Routing is validated on the public Solomon
> VRPTW benchmark. Every $ figure is a simulated model output, not a realised saving.

## What is inside

| Part | Method | Code |
|---|---|---|
| LP engine | dense two-phase simplex in numpy; Dantzig pricing with automatic Bland anti-cycling (pure Bland available) | `simplex.py` |
| Integer search | best-first branch-and-bound, node + time limit, statuses `OPTIMAL` / `FEASIBLE_TIMEOUT` (+gap) / `NO_SOLUTION_TIMEOUT` / `INFEASIBLE`, lazy-cut hook | `bnb.py` |
| Fleet MILP | type x zone integer allocation; capacity, availability, charging, drivers, coverage; time windows / range / access via trips per day ([formulation](reports/formulation.md)) | `fleet_model.py` |
| Stochastic model | two-stage SAA over 500 Latin-hypercube demand scenarios, solved by multi-cut L-shaped (Benders) branch-and-cut with exact recourse duals | `stochastic.py` |
| Baselines | greedy allocation (P50 / P90 targets), deterministic MILP at P50 / P90, brute-force enumeration (toy) | `fleet_model.py` |
| Scenario simulator | lognormal demand fitted to P50/P90 with a common network factor; vehicle breakdowns; charger downtime | `scenarios.py`, `analysis.py` |
| Routing | Solomon parser + contract, Solomon I1 insertion, local search (route elimination, relocate, 2-opt*, exchange), ruin-and-recreate, independent validator | `routing.py` |
| Production | cleaning -> contract -> feasibility pre-check -> solver with limits -> validator -> recommendation | `service.py`, `cli.py`, `app/api.py` |

## Results (sample run `38a1ec205210`, `fleet-opt demo`, all numbers from [results.json](artifacts/sample_run/38a1ec205210/results.json))

Every plan is scored on the **same 20,000 held-out Monte Carlo demand scenarios** (not the 500 it was
optimised on). Differences are paired (common random numbers) with Monte Carlo standard errors.

| Plan | E[total cost] $/day | vs stochastic (paired SE) | Service level | P(any shortfall) | Vehicles (EV) |
|---|---:|---:|---:|---:|---:|
| **Stochastic SAA (Benders, recommended)** | **8,509** | - | 97.99% | 40.1% | 21 (8) |
| Deterministic MILP at P90 | 8,536 | +27.2 (3.4) | 98.81% | 25.6% | 23 (7) |
| Greedy to P90 | 8,709 | +200.3 (5.1) | 99.23% | 18.6% | 26 (6) |
| Greedy to P50 | 9,570 | +1,061.0 (12.4) | 94.00% | 70.9% | 21 (7) |
| Deterministic MILP at P50 | 9,812 | +1,302.8 (14.9) | 92.27% | 79.8% | 18 (6) |

* **Planning to the median forecast is the expensive mistake** (+$1,303/day, +15%); a P90 deterministic plan
  is within 0.3% of the stochastic plan here, so it is a sound fallback. Simulated, synthetic network.
* Solver: Benders on 500 scenarios `OPTIMAL`, gap 0.0, 390 nodes, 3.2 s. Cross-check on 8 scenarios: the
  extensive-form B&B (155 nodes, 5.1 s) and Benders (0.9 s) agree to relative difference 0.0. On a 2x2 toy
  instance brute-force enumeration, B&B and Benders all give 712.10.
* Frontier (penalty swept $3-$50/unit, scored out of sample): operating cost $7,250 at 96.1% service,
  $7,740 at 98.0%, $8,381 at 99.4%, $8,606 at 99.6%.
* Sensitivity: EV units in the optimal plan fall from 12 (EV fixed cost x0.7) to 8 (x1.0), 1 (x1.15) and
  0 (x1.3). Re-planning for demand +20% needs 25 vehicles (fixed cost $4,605 vs $3,772/day).
* Stress test of the recommended plan: service 98.0% -> 95.8% (5% breakdowns), 93.2% (10% breakdowns),
  91.5% (25% chargers down), 93.9% (demand x1.2), 80.1% (all combined).

![Plan comparison](artifacts/sample_run/38a1ec205210/comparison.png)
![Cost vs service frontier](artifacts/sample_run/38a1ec205210/frontier.png)

### Routing benchmark (Solomon VRPTW, real data)

| Instance | I1 only (veh / dist) | I1 + local search + R&R (veh / dist double / dist trunc 1dp) | Reference (veh / dist) | Reference type | Gap |
|---|---|---|---|---|---:|
| C101, 25 | 3 / 211.58 | 3 / 191.81 / 191.3 | 3 / 191.3 | optimal, trunc1 [1] | 0.00% |
| R101, 25 | 8 / 667.07 | 8 / 618.33 / 617.1 | 8 / 617.1 | optimal, trunc1 [1] | 0.00% |
| RC101, 25 | 4 / 482.30 | 4 / 462.16 / 461.1 | 4 / 461.1 | optimal, trunc1 [1] | 0.00% |
| C101, 100 | 10 / 852.95 | 10 / 828.94 / 827.3 | 10 / 828.94 | best known, double [2] (RT) | 0.00% |
| R101, 100 | 20 / 1,825.93 | 19 / 1,657.98 / 1,652.8 | 19 / 1,650.80 | best known, double [2] (H) | 0.43% |

Gap is computed under the reference's own convention: Solomon's optimal values come from exact methods that
minimise distance with arcs **truncated to one decimal** (KDMSS = Kohl, Desrosiers, Madsen, Solomon & Soumis
1999); SINTEF best-known values minimise vehicles first, then distance in **double precision** (RT = Rochat &
Taillard 1995, H = Homberger 2000). **This code searches in double precision and re-scores every solution under
both conventions** with an independent validator; all five solutions pass under both. For reference, the
distance-minimising optima for the 100-customer instances are C101 10 / 827.3 and R101 20 / 1,637.7
(trunc1) [1]; our trunc1 distances are 0.00% and 0.92% above them. RC101 with 100 customers was not in the
provided data, so it is not reported. Runtimes: 2-3 s (25 customers), 33 s and 64 s (100 customers).

![Route map R101](artifacts/sample_run/38a1ec205210/route_map.png)

### Data cleaning (explicit, logged)

The sample network is clean (every rule reports 0 rows). On the dirty fixture
(`fleet-opt validate --vehicles tests/fixtures/vehicles_dirty.csv --zones tests/fixtures/zones_dirty.csv`):

| Table | Rule | Action | Rows |
|---|---|---|---:|
| vehicle_types | duplicate type name | drop (keep first) | 1 |
| vehicle_types | missing / non-numeric value | drop | 1 |
| vehicle_types | non-positive capacity/speed/range or negative cost | drop | 1 |
| zones | duplicate zone id | drop (keep first) | 1 |
| zones | missing coordinates or id | drop (zone cannot be planned) | 1 |
| zones | negative demand quantile | clip to 0 | 1 |
| zones | P90 < P50 (quantiles crossed) | swap | 1 |
| zones | time window ready > due | swap start/end | 1 |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                   # 77 tests: LP/B&B correctness, constraints, timeouts, routing, service
python scripts/download_data.py          # Solomon JSON -> data/raw/solomon (sha256-checked)
fleet-opt demo --out artifacts/runs      # full study -> artifacts/runs/<run_id>/ (about 3 min)
fleet-opt demo --fast                    # skip frontier and sensitivity re-solves
fleet-opt plan --vehicles configs/inputs/vehicle_types.csv --zones configs/inputs/zones.csv   # JSON plan
fleet-opt validate --vehicles my_vehicles.csv --zones my_zones.csv                           # cleaning + contract
fleet-opt benchmark --data data/raw/solomon                                                  # routing only
```

Exit codes: 0 ok, 2 data contract violation, 3 infeasible input refused (reasons printed).
Docker: `docker build -t fleet-opt . && docker run --rm fleet-opt` (fast demo, no Solomon data in the image).
API: `uvicorn app.api:app` serves `/runs`, `/runs/{id}`, `/runs/{id}/report` and `POST /plan` (422 with
reasons for infeasible input).

## Pipeline

```
vehicle_types.csv, zones.csv
  -> cleaning (per-rule log) -> data contract (exit 2) -> feasibility pre-check (exit 3 / HTTP 422)
  -> scenarios: 500 LHS in-sample (scenario_id) + 20,000 MC held-out
  -> Benders branch-and-cut (time + node limit) -> independent plan validator
  -> status OPTIMAL | FEASIBLE_TIMEOUT (gap) | FALLBACK_HEURISTIC (validated greedy)
  -> baselines, held-out comparison, stress tests, frontier, sensitivity
  -> Solomon routing benchmark (if data present)
  -> artifacts/runs/<run_id>/{results.json, report.html, report.md, plan.csv, comparison.csv, frontier.csv,
                              sensitivity_*.csv, stress.csv, routing.csv, routes.json, solver_log.csv, *.png}
```

`run_id` = sha256(input tables + Solomon files + config + version)[:12]; folders are immutable, `LATEST` points
at the newest.

## Validation gates (tests)

| Gate | Test |
|---|---|
| LP optimum vs textbook, vertex enumeration (6 random LPs), degenerate cycling (Beale), unbounded, infeasible, free/bounded variables, redundant rows | `test_simplex.py` |
| B&B = brute force (knapsack); integrality; infeasible; unbounded; node/time limit never `OPTIMAL`; infeasible incumbents rejected | `test_bnb.py` |
| Toy fleet: B&B = Benders = brute force; Benders = extensive form; recourse greedy = LP; Benders cut is a global under-estimator; availability, charging, coverage, access constraints; hard-demand infeasible | `test_fleet_model.py` |
| Scenario quantiles recover P50/P90 (known truth); LHS reproducible; disruption bounds | `test_scenarios.py` |
| Solomon contract (duplicate ids, demand > capacity, unreachable, ready > due); I1 + local search feasible and deterministic; validator catches missing / duplicate customers, capacity, time windows, wrong distance, too many vehicles | `test_routing.py` |
| Timeout never labelled optimal; invalid solver plan discarded for a flagged fallback; infeasible input refused with the zone named | `test_service.py` |
| Each cleaning rule; dirty fixture; contract errors | `test_cleaning.py` |
| Artifacts, deterministic run_id, CLI exit codes 0/2/3, monitoring | `test_pipeline.py` |
| scipy `linprog` / `milp` cross-checks, FastAPI | run in CI (`dev` extra); skipped in the sandbox |

## Repository layout

```
configs/      default.yaml (strict, validated); inputs/ sample vehicle + zone tables
src/fleet_opt simplex, bnb, fleet_model, stochastic, scenarios, routing, analysis, service, monitoring,
              data (cleaning + contract), report, pipeline, cli, adapters (optional scipy cross-check)
tests/        unit, integration, edge-case and reproducibility tests; fixtures < 10 KB
app/          FastAPI: read-only run browser + POST /plan
reports/      formulation.md, technical_design.md, business_memo.md
docs/         design_memo.md
artifacts/    sample_run/38a1ec205210/ committed example (report.html is self-contained)
scripts/      download_data.py
RUNBOOK.md    schedule, monitoring thresholds, failure modes, rollback, release checklist
```

## Limitations

* Synthetic network and costs. The model ranks plans under its assumptions; it does not know real costs.
* Trips are trip-equivalents (fractional loads allowed) and windows enter as trips per day; stop sequencing is
  only validated on Solomon instances, not on the synthetic zones.
* The SAA plan is optimal for 500 sampled scenarios; the held-out estimate measures its cost, but the gap to
  the true stochastic optimum is not bounded here. Breakdowns and charger outages are stress-tested only.
* The dense simplex is for small models (a few hundred rows); larger networks should use HiGHS via the adapter.
* Routing heuristics are deterministic for a seed; a different seed or iteration budget can change R101-100
  (an earlier 200-iteration run found 20 vehicles / 1,655.81).

## References

1. M. M. Solomon, optimal solutions for C1/R1/RC1 problems, from exact methods (KDMSS: Kohl, Desrosiers, Madsen,
   Solomon & Soumis 1999), [archived page](https://web.archive.org/web/2019/http://web.cba.neu.edu/~msolomon/c1c2solu.htm)
   (also r1r2solu.htm, rc12solu.htm). Values checked 2026-12-05.
2. SINTEF TOP, [Solomon benchmark, 100 customers](https://www.sintef.no/projectweb/top/vrptw/100-customers/)
   (hierarchical objective, double precision). Values checked 2026-12-05. Overview:
   [SINTEF Solomon benchmark](https://www.sintef.no/projectweb/top/vrptw/solomon-benchmark/).
3. M. M. Solomon (1987), *Algorithms for the Vehicle Routing and Scheduling Problems with Time Window
   Constraints*, Operations Research 35(2) (I1 insertion heuristic).
4. R. M. Van Slyke & R. Wets (1969), L-shaped linear programs (Benders decomposition for two-stage stochastic
   programs); A. J. Kleywegt, A. Shapiro & T. Homem-de-Mello (2002), sample average approximation.
5. R. G. Bland (1977), new finite pivoting rules for the simplex method; E. M. L. Beale (1955), cycling example.
6. JSON instances: [gaopan812/VRPTW_solomon_instances](https://github.com/gaopan812/VRPTW_solomon_instances).

---

Built by Alan Varkey · [Portfolio](https://alanvark.github.io/ds-portfolio/) · [LinkedIn](https://www.linkedin.com/in/alanvarkey1) · [GitHub](https://github.com/AlanVark). One of eight projects in [ds-portfolio](https://github.com/AlanVark/ds-portfolio).
