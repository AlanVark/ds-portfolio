# Data manifest

No raw data is committed. `data/raw/` and `data/snapshots/` are gitignored.

| Dataset | Real / synthetic | Source | Licence / terms | sha256 | How it is used |
|---|---|---|---|---|---|
| Synthetic M5-schema snapshot | synthetic | `demand-forecast snapshot` (`src/demand_forecast/simulate.py`, seed in config) | generated, MIT with the code | deterministic per config; the run_id hashes the frames | Default demo and sample run. Same three files and columns as M5, plus `truth.json` listing every planted issue. |
| M5 Forecasting - Accuracy (Walmart unit sales) | real | https://www.kaggle.com/competitions/m5-forecasting-accuracy | Kaggle competition rules (login and acceptance required; redistribution not allowed) | not pinned here (not downloadable without login); `scripts/download_data.py` prints the sha256 of your copy | Optional: `demand-forecast run --data data/raw/m5`. Not used for any number in this repository. |
| `tests/fixtures/m5_tiny/` | hand-made | written by hand for the tests | MIT with the code | small CSVs (< 5 KB) | Loader and cleaning tests with exact expected counts. Not sampled from M5. |

## Files the pipeline reads (M5 layout)

* `sales_train_evaluation.csv`: `id, item_id, dept_id, cat_id, store_id, state_id, d_1 .. d_N` (wide daily unit sales)
* `calendar.csv`: `date, wm_yr_wk, weekday, wday, month, year, d, event_name_1, event_type_1, event_name_2,
  event_type_2, snap_CA, snap_TX, snap_WI` (one row per day, extends 28 days past the last sales day)
* `sell_prices.csv`: `store_id, item_id, wm_yr_wk, sell_price` (weekly; no row = item not on sale)

## Running on real M5

```bash
python scripts/download_data.py --zip m5-forecasting-accuracy.zip   # after downloading from Kaggle
demand-forecast validate --data data/raw/m5
demand-forecast run --data data/raw/m5 --out artifacts/runs
```

Full M5 is 30,490 series x 1,941 days. The loader melts only the stores you keep: set `data.stores: [CA_1]`
(and optionally `data.max_items_per_store`) in a copy of `configs/default.yaml` for a laptop run. Real M5 has
no planted-issue truth file, so the "planted vs found" table is omitted; every other step is unchanged.

The fixture and the synthetic generator never contain personal data. No secrets are needed.
