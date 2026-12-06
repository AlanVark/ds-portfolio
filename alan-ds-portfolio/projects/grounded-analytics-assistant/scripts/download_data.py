"""This project uses only synthetic data, so there is nothing to download.

Kept for repository-layout parity with the other portfolio projects. It regenerates the synthetic corpus,
raw (dirty) tables and benchmark deterministically from configs/default.yaml:

    python scripts/download_data.py   # = grounded-assistant generate-data --out data/synthetic
"""
from __future__ import annotations

import sys

from grounded_assistant.cli import main

if __name__ == "__main__":
    sys.exit(main(["generate-data", "--out", "data/synthetic", *sys.argv[1:]]))
