"""Download public datasets used by this project into data/raw/ and verify their sha256.

Usage:  python scripts/download_data.py [hillstrom]

Hillstrom (MineThatData E-Mail Analytics and Data Mining Challenge, 2008)
  Official page : https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html
  CSV mirror    : the file linked from that page (historically served from minethatdata.com). The URL below
                  is the mirror this project was validated against; if it moves, download the CSV from the
                  official page by hand, save it as data/raw/hillstrom.csv and re-run this script to verify
                  the checksum.
  Terms         : published by Kevin Hillstrom for public analysis; check the page before redistributing.
                  This repository commits only a synthetic fixture with the same schema, never the raw file.

The core package never makes network calls; this script is the only place that does.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

DATASETS = {
    "hillstrom": {
        "page": "https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html",
        "url": "http://www.minethatdata.com/"
               "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
        "file": "hillstrom.csv",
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


def fetch(name: str) -> Path:
    spec = DATASETS[name]
    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / spec["file"]
    if not dest.exists():
        url = spec["url"]
        if not url.startswith(("http://www.minethatdata.com/", "https://")):
            raise ValueError(f"refusing unexpected URL: {url}")
        print(f"downloading {name} from {url}")
        urllib.request.urlretrieve(url, dest)  # noqa: S310  (fixed, allow-listed URL)
    got = sha256(dest)
    if got != spec["sha256"]:
        raise SystemExit(f"{name}: sha256 mismatch ({got}); expected {spec['sha256']}. "
                         f"Download by hand from {spec['page']}")
    print(f"{name}: ok ({dest}, sha256 verified)")
    return dest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("names", nargs="*", default=list(DATASETS), choices=list(DATASETS))
    args = p.parse_args(argv)
    for n in args.names:
        fetch(n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
