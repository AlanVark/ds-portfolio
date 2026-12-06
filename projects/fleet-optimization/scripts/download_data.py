"""Download the Solomon VRPTW benchmark instances (JSON) into data/raw/solomon and verify sha256.

Source: github.com/gaopan812/VRPTW_solomon_instances (a JSON conversion of M. M. Solomon's 1987 instances,
originally published at http://web.cba.neu.edu/~msolomon/problems.htm). Usage:

    python scripts/download_data.py [--out data/raw/solomon]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/gaopan812/VRPTW_solomon_instances/main"
FILES = {
    "solomon25_C101.json": ("solomon_25/C101.json",
                            "2c424987979ac4276ea4e2baa7703c986a69ef17a130f3285fa6a329fd168343", 4011),
    "solomon25_R101.json": ("solomon_25/R101.json",
                            "da9c96c47a0cac60735f1f69f6d667a1e0cba8021910dac3ed11ae37db0b74fd", 3979),
    "solomon25_RC101.json": ("solomon_25/RC101.json",
                             "b5248d395a393793804d36d0a59ef92d9d4a400b815ada83886d292c39451010", 3984),
    "solomon100_C101.json": ("solomon_100/C101.json",
                             "93697b6f5d273b3525f69abd0f89c400618e1f17fd5147156f0700bea4bab6b7", 15388),
    "solomon100_R101.json": ("solomon_100/R101.json",
                             "0dc7222eae292f1bdfa4f2bd268e6c1b624531b89ff3ea4bbb99153756739a59", 15261),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/raw/solomon")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name, (rel, sha, size) in FILES.items():
        target = out / name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == sha:
            print(f"ok (cached) {name}")
            continue
        url = f"{BASE}/{rel}"
        with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310  (fixed https URL)
            data = resp.read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != sha or len(data) != size:
            print(f"CHECKSUM MISMATCH {name}: {digest} ({len(data)} bytes)", file=sys.stderr)
            bad += 1
            continue
        target.write_bytes(data)
        print(f"downloaded {name} ({size} bytes, sha256 ok)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
