# Data manifest

| Dataset | Source | Licence / terms | sha256 (bytes) | Use here |
|---|---|---|---|---|
| Synthetic last-mile network (4 vehicle types, 6 zones) | `fleet_opt.data.sample_network()`; copy in `configs/inputs/*.csv` | generated, illustrative | n/a | fleet mix MILP, frontier, sensitivity, stress tests |
| Solomon VRPTW C101, 25 customers | [JSON conversion](https://github.com/gaopan812/VRPTW_solomon_instances) of [Solomon (1987)](http://web.cba.neu.edu/~msolomon/problems.htm) | research benchmark, no explicit licence stated; the data belongs to M. M. Solomon (1987) and is widely redistributed for research - check terms before redistributing | `2c424987979ac4276ea4e2baa7703c986a69ef17a130f3285fa6a329fd168343` (4,011) | routing benchmark |
| Solomon VRPTW R101, 25 customers | same | same | `da9c96c47a0cac60735f1f69f6d667a1e0cba8021910dac3ed11ae37db0b74fd` (3,979) | routing benchmark |
| Solomon VRPTW RC101, 25 customers | same | same | `b5248d395a393793804d36d0a59ef92d9d4a400b815ada83886d292c39451010` (3,984) | routing benchmark |
| Solomon VRPTW C101, 100 customers | same | same | `93697b6f5d273b3525f69abd0f89c400618e1f17fd5147156f0700bea4bab6b7` (15,388) | routing benchmark + route map |
| Solomon VRPTW R101, 100 customers | same | same | `0dc7222eae292f1bdfa4f2bd268e6c1b624531b89ff3ea4bbb99153756739a59` (15,261) | routing benchmark + route map |

`python scripts/download_data.py` fetches the Solomon files into `data/raw/solomon/` (ignored by git) and
checks every sha256. The pipeline reads `data/raw/solomon` by default and accepts `--data <folder>`.

JSON layout: `vehicle.number`, `vehicle.capacity`, `customers[id, x, y, demand, ready_time, due_time,
service_time]`, id 0 = depot.

## Committed test fixtures (`tests/fixtures/`, < 10 KB)

| File | Content |
|---|---|
| `solomon/solomon10_C101.json` | depot + first 10 customers of Solomon C101 (benchmark data, Solomon 1987), fleet set to 5 vehicles |
| `solomon/solomon12_R101.json` | depot + first 12 customers of Solomon R101, fleet set to 10 vehicles |
| `vehicles_dirty.csv`, `zones_dirty.csv` | synthetic network with injected defects: duplicate type and zone, zero capacity + negative cost, missing value, negative demand, crossed P50/P90, inverted time window, missing coordinates |

## Best-known / optimal reference values
Verified on 2026-12-05 and hard-coded with sources in `fleet_opt.routing.BEST_KNOWN`; see the README.

Do not commit real operational data, credentials or personal data.
