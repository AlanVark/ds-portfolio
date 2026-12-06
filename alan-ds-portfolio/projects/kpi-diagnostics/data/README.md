# Data manifest

| Dataset | Source | Licence / terms | Use here |
|---|---|---|---|
| Synthetic operational facts (route batches: site, route type, UTC timestamp, load time, packages, labor hours, labor / fuel / fleet / other cost) | `kpi-diagnostics simulate` (seed 7, `src/kpi_diagnostics/simulate.py`) | generated, MIT with the code | primary demo and every test |
| Synthetic site master (12 sites, 5 IANA time zones incl. America/Phoenix without DST) | same generator | generated | business-date localisation |
| Synthetic policy events (one site-level event with a comparison group, one network-wide event) | same generator | generated | DiD design vs accounting labels |
| `truth.json` | same generator | generated | planted driver contributions, oracle estimands; never read as a model input |

No public dataset is needed: the point of this project is recovering drivers of KNOWN size, which real data
cannot provide. `scripts/download_data.py` therefore only writes the synthetic inputs to `data/raw/synthetic/`.
No committed test fixture is sampled from any third-party dataset.

## Planted drivers and defects (default config)

| Item | Setting |
|---|---|
| Route mix shift (comparison period) | urban x0.90, suburban x0.98, rural x1.18, same-day x1.50 package volume |
| Network labor efficiency (no event) | labor $/pkg -6% everywhere |
| Fuel repricing (event at ALL sites) | fuel $/pkg +5% |
| Site policy (event at S03, S08) | labor $/pkg +12% at those sites |
| Accounting reclass | 40% of fleet cost booked as "other" at S05 for 7 days (zero-sum) |
| Labor spikes | 3 one-day labor x1.6 spikes at other sites |
| Duplicates / restatements / late loads | 1.5% exact duplicates; 1% preliminary loads corrected 2-5 days later; 3% of last-week batches load 3 days late |
| Missing site | S12 feed never delivers the last 6 days |
| Zero denominators | S06 same-day route has 0 packages for 3 days while the fleet lease accrues |
| Time zones | night batches close 23:20-23:55 local (next day in UTC); the comparison period contains the 1 Nov 2026 DST change |

Do not commit real operational data, credentials or personal data. `data/raw/` and `data/synthetic/` are
ignored by git.
