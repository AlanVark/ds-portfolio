"""Regenerate the small synthetic test fixture(s). No real customer rows are ever written.

    python scripts/make_fixtures.py

tests/fixtures/hillstrom_sample.csv: 900 synthetic customers with the Hillstrom schema and randomized
assignment, from causal_impact.hillstrom.simulate_hillstrom(seed=20080320). The zip value "Suburban" is written
with the published file's spelling "Surburban" so the cleaning fix is exercised by the tests.
"""
from __future__ import annotations

from pathlib import Path

from causal_impact.hillstrom import simulate_hillstrom

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = simulate_hillstrom(900, seed=20080320)
    df["zip_code"] = df["zip_code"].replace({"Suburban": "Surburban"})
    path = OUT / "hillstrom_sample.csv"
    df.to_csv(path, index=False)
    print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
