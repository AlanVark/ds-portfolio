"""Download the public Hillstrom e-mail experiment and verify its sha256.

Usage: python scripts/download_data.py [--out data/raw/hillstrom.csv]

The file was published by Kevin Hillstrom (MineThatData) for the 2008 E-Mail Analytics and Data Mining
Challenge. Only this script touches the network; the package itself never does.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = ("http://www.minethatdata.com/"
       "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv")
SHA256 = "27bab8c5d3669f26ec08ebb50a0a78317542f29501156f2e2af6781fab4cd7e2"
BYTES = 3_900_976


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/hillstrom.csv")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, out)  # noqa: S310 - fixed, documented public URL
    digest = sha256(out)
    if digest != SHA256:
        print(f"sha256 mismatch: got {digest}, expected {SHA256} ({out.stat().st_size} vs {BYTES} bytes)")
        return 1
    print(f"ok: {out} ({out.stat().st_size:,} bytes, sha256 verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
