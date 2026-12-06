"""Download the two public datasets into data/raw/ and verify sha256 (run once; needs internet).

    python scripts/download_data.py            # both datasets
    python scripts/download_data.py --only ai4i

Sources (see data/README.md for licences):
  * UCI AI4I 2020 Predictive Maintenance Dataset (CC BY 4.0), id 601.
  * NASA C-MAPSS turbofan degradation data (public domain), via the NASA prognostics data repository.
If a URL moves, download manually and place the files as listed in EXPECTED; the hashes are the contract.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
AI4I_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
AI4I_ZIP_SHA = "f601f14294bcf190f9d720676b7f0aea46a26cde9ab8ebc7b4f8174d9d26b252"
CMAPSS_URL = ("https://phm-datasets.s3.amazonaws.com/NASA/"
              "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip")
EXPECTED = {
    "ai4i2020/ai4i2020.csv": "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e",
    "cmapss/train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "cmapss/test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "cmapss/RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
}


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _get(url: str) -> bytes:
    if not url.startswith("https://"):
        raise ValueError("only https downloads are allowed")
    with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 (https enforced above)
        return r.read()


def _find(z: zipfile.ZipFile, name: str) -> bytes | None:
    for info in z.infolist():
        base = info.filename.rsplit("/", 1)[-1]
        if base == name:
            return z.read(info)
        if base.lower().endswith(".zip"):
            found = _find(zipfile.ZipFile(io.BytesIO(z.read(info))), name)
            if found is not None:
                return found
    return None


def _save(rel: str, data: bytes) -> None:
    got = sha256(data)
    if got != EXPECTED[rel]:
        raise SystemExit(f"sha256 mismatch for {rel}: {got} (expected {EXPECTED[rel]})")
    out = RAW / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    print(f"ok  {rel}  {len(data):,} bytes")


def ai4i() -> None:
    blob = _get(AI4I_URL)
    if sha256(blob) != AI4I_ZIP_SHA:
        print("warning: AI4I zip hash differs from the manifest; checking the CSV itself", file=sys.stderr)
    data = _find(zipfile.ZipFile(io.BytesIO(blob)), "ai4i2020.csv")
    if data is None:
        raise SystemExit("ai4i2020.csv not found in the archive")
    _save("ai4i2020/ai4i2020.csv", data)


def cmapss(url: str) -> None:
    z = zipfile.ZipFile(io.BytesIO(_get(url)))
    for name in ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"):
        data = _find(z, name)
        if data is None:
            raise SystemExit(f"{name} not found in the archive")
        _save(f"cmapss/{name}", data)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=["ai4i", "cmapss"])
    p.add_argument("--cmapss-url", default=CMAPSS_URL)
    a = p.parse_args()
    if a.only in (None, "ai4i"):
        ai4i()
    if a.only in (None, "cmapss"):
        cmapss(a.cmapss_url)


if __name__ == "__main__":
    main()
