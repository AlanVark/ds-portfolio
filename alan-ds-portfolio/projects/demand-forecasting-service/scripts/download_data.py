"""Put the real M5 files into data/raw/m5/ (the Kaggle competition requires a login, so this script does not
download anything by itself).

1. Accept the competition rules at https://www.kaggle.com/competitions/m5-forecasting-accuracy
2. Download the data, e.g. with the Kaggle CLI:  kaggle competitions download -c m5-forecasting-accuracy
3. python scripts/download_data.py --zip m5-forecasting-accuracy.zip

The script extracts the three files the pipeline needs, checks their headers and prints their sha256 so a
team can pin the exact snapshot it used. Then run:
    demand-forecast validate --data data/raw/m5
    demand-forecast run --data data/raw/m5 --out artifacts/runs      # add data.stores in the config to subset
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

URL = "https://www.kaggle.com/competitions/m5-forecasting-accuracy"
NEEDED = {
    "sales_train_evaluation.csv": "id,item_id,dept_id,cat_id,store_id,state_id,d_1",
    "calendar.csv": "date,wm_yr_wk,weekday,wday,month,year,d,event_name_1",
    "sell_prices.csv": "store_id,item_id,wm_yr_wk,sell_price",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zip", help="path to the Kaggle competition zip")
    p.add_argument("--out", default="data/raw/m5")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.zip:
        with zipfile.ZipFile(args.zip) as z:
            for name in NEEDED:
                member = next((m for m in z.namelist() if m.endswith(name)), None)
                if member is None:
                    print(f"{name} not found in {args.zip}", file=sys.stderr)
                    return 1
                (out / name).write_bytes(z.read(member))
    missing = [n for n in NEEDED if not (out / n).exists()]
    if missing:
        print(f"Missing {missing} in {out}. Download them from {URL} (login required).", file=sys.stderr)
        return 1
    for name, header in NEEDED.items():
        with open(out / name, encoding="utf-8") as fh:
            first = fh.readline().strip()
        if not first.startswith(header):
            print(f"{name}: unexpected header {first[:80]!r}", file=sys.stderr)
            return 1
        print(f"{name}  sha256={sha256(out / name)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
