# Data manifest

| Dataset | Real / synthetic | Source | Licence / terms | sha256 | Use here |
|---|---|---|---|---|---|
| Station-week panel | synthetic | `causal-impact simulate` (seeded, `simulation.seed`) | generated | n/a (deterministic from config) | primary analysis with a known true effect; `--dirty N` injects bad records to exercise cleaning |
| Hillstrom e-mail experiment (64,000 customers, randomized) | real, public | official page: [MineThatData blog, 2008-03](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html); CSV mirror used: `http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv` | published by Kevin Hillstrom for public analysis; check the page before redistributing | `27bab8c5d3669f26ec08ebb50a0a78317542f29501156f2e2af6781fab4cd7e2` (3,900,976 bytes) | RCT benchmark + LaLonde-style check of naive / regression / IPW / AIPW |
| `tests/fixtures/hillstrom_sample.csv` (900 rows) | synthetic | seeded generator with the Hillstrom schema and randomized assignment | generated; contains no real customer rows | n/a | loader, contract and CLI tests |

## How to get the raw data

```bash
python scripts/download_data.py hillstrom     # -> data/raw/hillstrom.csv, sha256 verified
```

`data/raw/` is git-ignored. The pipeline reads `data/raw/hillstrom.csv` by default (`hillstrom.path` in the
config) and accepts `--data <path>` / `--hillstrom <path>` for any other location.

## Known quirks of the Hillstrom file (handled in `clean_hillstrom`)

* `zip_code` is spelled `Surburban` in 28,776 rows of the published file. This is relabelled `Suburban` and
  counted as a *fix* (rows kept), not a drop.
* `history_segment` contains commas (`7) $1,000 +`) and is quoted; it is not used as a feature (`history` is).

Do not commit real operational data, credentials or personal data.
