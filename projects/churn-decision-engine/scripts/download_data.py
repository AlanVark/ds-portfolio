"""Download the two public datasets into data/raw/ and verify their sha256.

    python scripts/download_data.py            # both datasets
    python scripts/download_data.py --csv      # also write online_retail_II.csv.gz (needs openpyxl)

Network access lives only in this script; the package itself never downloads anything.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

RAW = Path("data/raw")
SOURCES = {
    "online+retail+ii.zip": {
        "url": "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip",
        "sha256": "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb",
        "bytes": 45622418,
    },
    "hillstrom.csv": {
        "url": "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge"
               "_2008.03.20.csv",
        "sha256": "27bab8c5d3669f26ec08ebb50a0a78317542f29501156f2e2af6781fab4cd7e2",
        "bytes": 3900976,
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, meta: dict) -> Path:
    dest = RAW / name
    if dest.exists() and sha256(dest) == meta["sha256"]:
        print(f"ok (cached) {dest}")
        return dest
    print(f"downloading {meta['url']}")
    with urllib.request.urlopen(meta["url"], timeout=120) as r, open(dest, "wb") as fh:  # noqa: S310
        shutil.copyfileobj(r, fh)
    got = sha256(dest)
    if got != meta["sha256"]:
        dest.unlink()
        raise SystemExit(f"sha256 mismatch for {name}: {got} != {meta['sha256']}")
    print(f"ok {dest} ({dest.stat().st_size:,} bytes)")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="store_true", help="also export both Excel sheets to one csv.gz")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    z = fetch("online+retail+ii.zip", SOURCES["online+retail+ii.zip"])
    fetch("hillstrom.csv", SOURCES["hillstrom.csv"])
    with zipfile.ZipFile(z) as zf:
        member = next(m for m in zf.namelist() if m.lower().endswith(".xlsx"))
        target = RAW / "online_retail_II.xlsx"
        with zf.open(member) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
    print(f"extracted {target}")
    if args.csv:
        import pandas as pd

        sheets = pd.read_excel(target, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
        df = pd.concat(list(sheets.values()), ignore_index=True)  # sheet order kept: overlap is detectable
        df.to_csv(RAW / "online_retail_II.csv.gz", index=False)
        print(f"wrote {RAW / 'online_retail_II.csv.gz'} ({len(df):,} rows)")


if __name__ == "__main__":
    main()
