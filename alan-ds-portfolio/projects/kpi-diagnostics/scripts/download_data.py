"""This project uses synthetic data only; there is nothing to download.

Kept for the portfolio's common layout: running it writes the seeded synthetic inputs (facts, sites, events,
truth) to data/raw/synthetic/, which the pipeline can then read with `kpi-diagnostics run --data ...`.
No network access is used.
"""
from __future__ import annotations

import argparse
import sys

from kpi_diagnostics.cli import main as cli_main


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--out", default="data/raw/synthetic")
    a = p.parse_args(argv)
    return cli_main(["--config", a.config, "simulate", "--out", a.out])


if __name__ == "__main__":
    sys.exit(main())
