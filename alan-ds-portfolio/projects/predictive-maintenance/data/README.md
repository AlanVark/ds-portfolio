# Data manifest

| Dataset | Source | Licence / terms | sha256 (file) | Use here |
|---|---|---|---|---|
| UCI AI4I 2020 Predictive Maintenance (`ai4i2020/ai4i2020.csv`, 10,000 rows) | https://archive.ics.uci.edu/dataset/601 (zip: `https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip`, zip sha256 `f601f142…6b252`) | CC BY 4.0 (Matzka, 2020). **Synthetic in origin** | `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e` | failure-risk classifier |
| NASA C-MAPSS FD001 `train_FD001.txt` | NASA Prognostics Center of Excellence data repository (Turbofan Engine Degradation Simulation) | US Government work, public domain. **Simulated** | `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8` | RUL training, survival |
| C-MAPSS `test_FD001.txt` | same | same | `3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851` | official test inputs |
| C-MAPSS `RUL_FD001.txt` | same | same | `a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca` | official test truth |
| Telemetry stream | `reliability simulate-stream` (seeded) | generated | – | production path, shadow mode |

`python scripts/download_data.py` saves the files to `data/raw/` (gitignored) and refuses any file whose
hash differs. The pipeline reads `data/raw` by default; pass `--data <dir>` for another location with
the same `ai4i2020/` and `cmapss/` layout.

## Committed fixtures (`tests/fixtures/`, about 48 KB)
* `ai4i2020_head200.csv`: the first 200 rows of the AI4I 2020 CSV, **sampled from a CC BY 4.0 dataset**
  (attribution: S. Matzka, UCI Machine Learning Repository). It tests the header and unit handling.
* `train_FD001_unit1.txt`, `test_FD001_unit1.txt`: engine 1 from the public-domain C-MAPSS FD001 files.
  They test the whitespace format parser.

No credentials, personal data or operational data from any company are used or committed.
