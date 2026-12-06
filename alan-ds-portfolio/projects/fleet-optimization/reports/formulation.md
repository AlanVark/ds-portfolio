# Mathematical formulation: fleet mix and allocation under demand uncertainty

The decision for one planning day: **how many vehicles of each type to base in each delivery zone**, before
demand is known, so that expected cost (fixed + variable + penalty for undelivered units) is minimised while
availability, charging, driver, coverage, capacity, range and delivery-window rules hold.

## Sets

| Symbol | Meaning |
|---|---|
| $K$ | vehicle types (large van, small van, EV van, cargo bike) |
| $K^{EV} \subseteq K$ | types that recharge on zone chargers overnight |
| $Z$ | delivery zones (each with a satellite hub and its chargers) |
| $S$ | demand scenarios, probability $p_s$ ($\sum_s p_s = 1$) |
| $A = \{(k,z) : n_{kz} \ge 1\}$ | allowed type-zone pairs (at least one trip possible) |

## Parameters

| Symbol | Meaning | Source |
|---|---|---|
| $F_k$ | fixed cost per vehicle-day (lease + driver shift) | `vehicle_types.fixed_cost` |
| $Q_k$ | capacity per trip (units) | `capacity` |
| $\bar a_k$ | vehicles available | `available` |
| $h_k$ | charger hours needed per day ($k \in K^{EV}$) | `charge_hours` |
| $C_z$, $W$ | chargers in zone $z$; overnight charging window (h) | `zones.chargers`, `model.charger_window_hours` |
| $D^{max}$ | driver/rider pool | `model.driver_pool` |
| $m_z$ | minimum vehicles in zone $z$ (route coverage) | `model.min_vehicles_per_zone` |
| $\ell_{kz}$ | km per trip: $2\,\lVert x_z \rVert + \ell^{intra}_z$ | coordinates + `intra_km_per_trip` |
| $\tau_{kz}$ | hours per trip: $\ell_{kz}/v_k + \lambda_k + Q_k\,\sigma_z/60$ | speed, load time, service min/unit |
| $n_{kz}$ | trips per vehicle-day (below) | derived |
| $c_{kz}$ | variable cost per unit delivered: $(c^{km}_k \ell_{kz} + c^{h}_k \tau_{kz}) / Q_k$ | derived |
| $d_{zs}$ | demand of zone $z$ in scenario $s$ | scenario builder (P50/P90 quantiles) |
| $\pi$ | penalty per undelivered unit | `model.penalty_per_unit` |

**Time windows, range and access enter through $n_{kz}$** (pre-processing, so the model stays linear):

$$
n_{kz} = \begin{cases}
\min\left( \left\lfloor \dfrac{\min(H, b_z - a_z)}{\tau_{kz}} \right\rfloor,\ \left\lfloor \dfrac{R_k}{\ell_{kz}} \right\rfloor \right) & \text{if } \lVert x_z \rVert \le \rho_k \\
0 & \text{otherwise}
\end{cases}
$$

with shift length $H$, delivery window $[a_z, b_z]$, range on one charge $R_k$ (ICE types: tank range) and
maximum one-way distance $\rho_k$ (cargo bikes only reach the inner zones). The capacity of one vehicle of type
$k$ in zone $z$ is $U_{kz} = Q_k n_{kz}$ units per day.

## Decision variables

| Variable | Domain | Stage |
|---|---|---|
| $x_{kz}$ | $\mathbb{Z}_{\ge 0}$, $(k,z) \in A$ | first stage: vehicles based in zone $z$ |
| $w_{kzs}$ | $\mathbb{R}_{\ge 0}$ | recourse: units delivered by type $k$ in zone $z$, scenario $s$ |
| $u_{zs}$ | $\mathbb{R}_{\ge 0}$ | recourse: units not delivered |

The fleet size of each type is $y_k = \sum_z x_{kz}$ (a definition, not a separate variable).

## Objective

$$
\min \; \sum_{(k,z) \in A} F_k\, x_{kz} \;+\; \sum_{s \in S} p_s \Big[ \sum_{(k,z) \in A} c_{kz}\, w_{kzs} + \pi \sum_{z} u_{zs} \Big]
$$

## Constraints

$$
\begin{aligned}
& w_{kzs} \le U_{kz}\, x_{kz} && \forall (k,z) \in A,\ s && \text{(vehicle capacity)} \\
& \textstyle\sum_{k:(k,z)\in A} w_{kzs} + u_{zs} = d_{zs} && \forall z, s && \text{(volume balance)} \\
& \textstyle\sum_{z} x_{kz} \le \bar a_k && \forall k && \text{(availability)} \\
& \textstyle\sum_{k \in K^{EV}} h_k\, x_{kz} \le C_z W && \forall z && \text{(charging)} \\
& \textstyle\sum_{(k,z) \in A} x_{kz} \le D^{max} && && \text{(drivers)} \\
& \textstyle\sum_{k} x_{kz} \ge m_z && \forall z: d_z > 0 && \text{(route coverage)} \\
& x_{kz} \in \mathbb{Z}_{\ge 0},\ w, u \ge 0
\end{aligned}
$$

**Hard-demand variant** (`demand_mode: hard`): $u_{zs} = 0$ for all $z, s$, i.e. every scenario must be
served in full (a robust plan over the scenario set). It is infeasible when demand exceeds what any allowed
fleet can deliver; the service refuses such input with the zone named.

**Valid bounds** used by the solver: $x_{kz} \le \min\{\bar a_k,\ \lceil \max_s d_{zs} / U_{kz} \rceil,\
\lfloor C_z W / h_k \rfloor\ (k \in K^{EV}),\ D^{max}\}$ (more vehicles of one type than needed to carry the
largest scenario alone can only add fixed cost).

**Modelling approximation.** Trips are *trip-equivalents*: $w/Q_k$ may be fractional, so a vehicle's
capacity is $U_{kz}$ per day but partial last trips cost proportionally. Real tours are validated separately
on the Solomon VRPTW benchmark (routing part).

## Recourse structure and the L-shaped (Benders) method

For a fixed plan $\hat x$ the recourse separates by zone and scenario into a continuous knapsack with linear
costs. Filling demand with the cheapest-per-unit types first (only types with $c_{kz} < \pi$) is optimal. Its
dual is explicit: the demand-row dual is the marginal cost
$\mu_{zs} = \pi$ if $u_{zs} > 0$, else the unit cost of the most expensive type used; the capacity dual of
type $k$ is $\lambda_{kzs} = \max(0, \mu_{zs} - c_{kz})$. The expected recourse of zone $z$,
$\mathcal{R}_z(x_{\cdot z})$, is convex and piecewise linear in $x$ (an LP value function in its right-hand side),
so for any visited $\hat x$

$$
\eta_z \;\ge\; \mathcal{R}_z(\hat x_{\cdot z}) \;-\; \sum_k U_{kz} \Big(\sum_s p_s \lambda_{kzs}\Big) (x_{kz} - \hat x_{kz})
$$

is a valid optimality cut. The master problem is

$$
\min \sum F_k x_{kz} + \sum_z \eta_z \quad \text{s.t. first-stage constraints, cuts, } \eta \ge 0,\ x \in \mathbb{Z}_{\ge 0}.
$$

It is solved as **one branch-and-cut tree** (own simplex + B&B): Kelley cutting planes on the LP relaxation
first, then lazy cuts whenever an integral node has $\eta_z < \mathcal{R}_z(x)$. The master bound is a valid
lower bound on the scenario model; the status is `OPTIMAL` only if the tree is exhausted within `mip_gap`.

Cross-checks in the code: the extensive form above (all $w$, $u$ explicit) solved by B&B equals the Benders
objective on the same scenarios (relative difference 0.0 in the sample run, 8 scenarios), and on a 2-type x
2-zone toy both equal brute-force enumeration of every integer plan.

## Demand scenarios: how forecast uncertainty enters

Forecasts arrive as P50 and P90 per zone. Each zone's demand is lognormal with
$\mu_z = \ln P50_z$, $\sigma_z = (\ln P90_z - \ln P50_z) / \Phi^{-1}(0.9)$; zones share a network factor
$g$: $\ln d_{zs} = \mu_z + \sigma_z(\sqrt{\rho}\, g_s + \sqrt{1-\rho}\, e_{zs})$. Optimisation uses a Latin
hypercube sample (500 scenarios); evaluation uses an independent Monte Carlo sample (20,000 scenarios) so the
in-sample optimism of sample average approximation does not leak into the reported cost.

## Simple solvers kept for comparison

* **Greedy allocation**: per zone (coverage first, then largest demand first) add the vehicle with the lowest
  effective cost per unit until the zone's P50 or P90 target is covered or a limit binds.
* **Deterministic MILP**: the same model with one scenario at P50 (the "expected value" plan) or P90.
* **Brute force**: enumerate every integer plan within the valid bounds (toy instances only).
