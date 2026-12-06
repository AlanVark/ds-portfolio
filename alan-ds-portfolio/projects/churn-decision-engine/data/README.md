# Data manifest

| Dataset | Real / synthetic | Source | Licence / terms | sha256 | Use here |
|---|---|---|---|---|---|
| UCI Online Retail II (2 Excel sheets, 2009-12-01 to 2011-12-09, 1,067,371 rows) | real | [UCI ML Repository #502](https://archive.ics.uci.edu/dataset/502/online+retail+ii), `online+retail+ii.zip` (45,622,418 bytes) | CC BY 4.0 (Chen, 2019) | zip: `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb` | churn risk: cleaning, snapshots, labels, models |
| Online Retail II as one csv.gz (both sheets concatenated in order) | real (derived) | `scripts/download_data.py --csv` | CC BY 4.0 | sandbox copy: `c21f8b10502e62cc0aa966e2d86e9d22b9eaa95c23a0c0ff3ec76a9df453ceba` (pandas-version dependent) | faster loading; same rows as the xlsx |
| Kevin Hillstrom MineThatData E-Mail Analytics challenge (64,000 customers, randomized) | real | [MineThatData blog, 2008](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) | publicly released for analysis; check the author's terms before redistributing | `27bab8c5d3669f26ec08ebb50a0a78317542f29501156f2e2af6781fab4cd7e2` | causal uplift only; NEVER used as churn labels |
| `tests/fixtures/online_retail_ii_sample.csv` (342 rows, 29 KB) | real sample | sampled from Online Retail II: two customers' early histories, both copies of two invoices in the sheet overlap, and random rows of each dirty-data type | CC BY 4.0, attribution: Chen, D. (2019) Online Retail II, UCI ML Repository | - | cleaning test on real formatting |
| Synthetic retail transactions + synthetic Hillstrom-style experiment | synthetic | `churn_engine.synthetic` (seeded) | generated | - | tests, `churn-engine demo`, uplift recovery tests with known truth |

## How the raw data is used

* `data/raw/` is gitignored. `python scripts/download_data.py` downloads from the official URLs and checks the
  sha256 above. The pipeline reads `data/raw/...` by default; pass `--data` / `--hillstrom` to point elsewhere.
* Raw customer ids are replaced by a salted SHA-256 (`CHURN_ID_SALT` environment variable; the demo salt in
  `configs/default.yaml` is for the public sample run only). No raw ids, names or addresses appear in any output.
* The Online Retail II file has no personal data beyond a numeric customer id and country, but the
  pseudonymisation is applied anyway so the pipeline is safe to point at real CRM extracts.
* Never commit real customer data, credentials or salts.
