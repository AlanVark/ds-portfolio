# Data manifest

| Dataset | Real / synthetic | Source | Terms | sha256 | How it is used |
|---|---|---|---|---|---|
| Hillstrom MineThatData E-Mail Analytics Challenge (2008), 64,000 customers | Real, public | http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv | Released publicly by Kevin Hillstrom for the 2008 data-mining challenge and widely used in uplift/experimentation teaching; no explicit licence file, so the raw file is **not** redistributed here | `27bab8c5d3669f26ec08ebb50a0a78317542f29501156f2e2af6781fab4cd7e2` (3,900,976 bytes) | Real-data example: `exptoolkit analyze --data data/raw/hillstrom.csv` |
| Synthetic Hillstrom-schema experiments | Synthetic | `exptoolkit.simulate.simulate_hillstrom_like` | n/a | n/a | demo command and all pipeline/CLI tests (known effects) |
| Monte Carlo scenarios (IID, clustered, paired, counts, ratios, missingness, SRM, peeking) | Synthetic | `exptoolkit.simulate` | n/a | n/a | validation suite (`exptoolkit simulate`) and tests |

* `python scripts/download_data.py` saves the CSV to `data/raw/hillstrom.csv` (gitignored) and verifies the sha256.
* No raw rows are committed. The committed sample run contains only aggregates (counts, means, effects, CIs).
* Tests never need the raw file; there are no fixtures sampled from it.
* Columns used: `segment` (arm: Mens E-Mail / Womens E-Mail / No E-Mail), `visit`, `conversion`, `spend` (two-week
  outcomes), `history` (dollars spent in the 12 months *before* the campaign: a pre-treatment covariate),
  `mens` / `womens` (bought that merchandise in the past year: pre-treatment segment).
* No personal data: the file has no customer identifiers. No secrets are stored anywhere in this project.
