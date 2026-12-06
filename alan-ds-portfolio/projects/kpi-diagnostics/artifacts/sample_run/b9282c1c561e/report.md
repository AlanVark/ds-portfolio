# KPI diagnostics - run `b9282c1c561e`

Metric `cost_per_package` v2.0.0 (hash bc3e9bc5b72f), snapshot `c87216969e63`.

**Cost per package rose +4.8% (+0.113 $/pkg, 95% CI [+0.104, +0.124]): volume mix added +0.140, while like-for-like rates moved -0.026.**

Accounting decomposition is not causation; only design-backed events are labelled causal.

## Shapley factors ($/pkg)

| Factor | $/pkg | 95% CI |
|---|---|---|
| Site mix | +0.0004 | [-0.0002, +0.0009] |
| Route mix | +0.1394 | [+0.1354, +0.1431] |
| Labor rate | -0.0438 | [-0.0516, -0.0341] |
| Fuel rate | +0.0195 | [+0.0186, +0.0203] |
| Fleet rate | -0.0066 | [-0.0097, -0.0042] |
| Other rate | +0.0046 | [+0.0019, +0.0078] |
| Zero-volume cost | +0.0000 | [+0.0000, +0.0000] |
| Total | +0.1135 | [+0.1044, +0.1240] |

![waterfall](waterfall.png)

## Bridge variants

| Variant | Mix | Rate | Interaction |
|---|---|---|---|
| base weighted rate | +0.1390 | -0.0255 | +0.0000 |
| comparison weighted rate | +0.1406 | -0.0271 | +0.0000 |
| three term | +0.1406 | -0.0255 | -0.0016 |
| midpoint shapley | +0.1398 | -0.0263 | +0.0000 |

## Simpson check (route_type)

every route_type improved (within-group rate effect -0.0260) but volume moved toward costlier groups (mix effect +0.1395), so the total moved +0.1135

![simpson](simpson.png)

## Hypotheses

| # | Hypothesis | Estimate | CI | Verdict | Label |
|---|---|---|---|---|---|
| 1 | Mix shifted toward costlier route types / sites | +0.1398 | [+0.1360, +0.1435] | supported | accounting contribution (not causal) |
| 2 | Labor productivity improved at sites without a site-level event | -0.0611 | [-0.0691, -0.0516] | supported | accounting contribution (not causal) - no design (no event explains it) |
| 3 | Event new_sort_process raised cost at its sites (S03, S08) | +0.0323 | [+0.0297, +0.0348] | supported | causal estimate (DiD; assumes parallel trends) |
| 4 | Event fuel_contract_reprice moved the fuel rate | +0.0195 | [+0.0186, +0.0203] | supported | accounting contribution (not causal) - no comparison group (0 untreated sites) |
| 5 | Volume growth changed unit cost (scale effect) | n/a | [n/a, n/a] | inconclusive | accounting contribution (not causal) |
| 6 | The rise is a data artefact (duplicates, late data, time zone, missing site) | +0.1135 | [+0.1044, +0.1240] | refuted | data quality |
| 7 | Like-for-like rates rose (rates, not mix, drove the increase) | -0.0255 | [-0.0328, -0.0162] | refuted | accounting contribution (not causal) |
| 8 | Mix alone explains the change | -0.0255 | [-0.0328, -0.0162] | refuted | accounting contribution (not causal) |
| 9 | Fleet cost really fell | -0.0066 | [-0.0097, -0.0042] | refuted | accounting contribution (not causal) |

## Verification plan

1. Switchback test of new_sort_process: alternate the old and new process by week at S03, S08 for 4 weeks, comparison sites unchanged (the only driver with a causal design; reversible and controllable)
2. Find what improved labor productivity at untreated sites before crediting it; if a practice is identified, roll it out in a staggered order so it has a comparison group (large saving with no design: currently unexplained)
3. Treat the mix shift as demand, not inefficiency: re-forecast cost per package at the new route mix and review pricing / surcharges for costlier route types (largest contribution, but not a cost-efficiency problem)
4. Confirm the fuel repricing against contract invoices (price x volume); no comparison group exists, so only an invoice audit can verify it (accounting contribution with no design)

## Cleaning log

| Rule | Rows in | Affected | Action |
|---|---|---|---|
| loaded after snapshot (as-of) | 10968 | 0 | excluded; picked up by a later snapshot |
| exact duplicate rows | 10968 | 162 | dropped |
| superseded versions (restatements) | 10806 | 102 | latest version as of snapshot kept |
| UTC date differs from local business date | 10704 | 5353 | re-dated to site-local business date |
| zero-package segment-days | 5352 | 3 | kept in cost totals; daily rate set to null, not 0 or inf |
| site coverage < 95% in a period | 5352 | 424 | site excluded from both periods: ['S12'] |

## Synthetic truth recovery

| Quantity | Estimate | Truth | Error | Tolerance | Passed |
|---|---|---|---|---|---|
| total change | +0.1135 | +0.1059 | +0.0076 | 0.0104 | True |
| mix (site + route) | +0.1398 | +0.1389 | +0.0009 | 0.0100 | True |
| rate_labor | -0.0438 | -0.0490 | +0.0052 | 0.0100 | True |
| rate_fuel | +0.0195 | +0.0192 | +0.0003 | 0.0100 | True |
| rate_fleet | -0.0066 | -0.0076 | +0.0010 | 0.0100 | True |
| rate_other | +0.0046 | +0.0044 | +0.0002 | 0.0100 | True |
| rate at constant mix | -0.0255 | -0.0318 | +0.0063 | 0.0100 | True |
| policy ATT on metric (DiD) | +0.0323 | +0.0329 | -0.0006 | 0.0100 | True |

Synthetic data; dollar figures are illustrative.