"""Command line entry point: demand-forecast {snapshot,validate,run,demo}."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import load_config
from .contracts import DataContractError
from .m5io import read_m5, write_m5
from .pipeline import run, validate_snapshot, write_artifacts
from .simulate import simulate_m5

DEFAULT_CONFIG = "configs/default.yaml"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="demand-forecast", description=__doc__)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot", help="write a synthetic snapshot in the M5 file format")
    s.add_argument("--out", default="data/snapshots/synthetic")
    v = sub.add_parser("validate", help="contract + cleaning checks only (exit 2 on violation)")
    v.add_argument("--data", default="data/raw/m5")
    r = sub.add_parser("run", help="full job on an M5-format snapshot directory")
    r.add_argument("--data", default="data/raw/m5")
    r.add_argument("--out", default="artifacts/runs")
    d = sub.add_parser("demo", help="synthetic snapshot -> full job")
    d.add_argument("--out", default="artifacts/runs")
    return p


def _summary(result: dict, run_dir: Path) -> dict:
    pol = result["capacity"]["policies"]["policies"]
    return {"run_id": result["run_id"], "champion": result["gate"]["champion"],
            "fallback": result["gate"]["fallback"], "model_version": result["forecast"]["model_version"],
            "critical_ratio": round(result["capacity"]["critical_ratio"], 4),
            "simulated_cost_per_store_day": {k: round(v["mean_cost"], 2) for k, v in pol.items()},
            "alerts": len(result["monitoring"]["alerts"]), "artifacts": str(run_dir)}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = load_config(args.config)
    try:
        if args.cmd == "snapshot":
            sim = simulate_m5(cfg.simulation)
            out = write_m5(sim.sales, sim.calendar, sim.prices, args.out, cfg.data)
            (Path(out) / "truth.json").write_text(json.dumps(sim.truth, indent=2), encoding="utf-8")
            print(json.dumps({"written": str(out)}))
        elif args.cmd == "validate":
            prep = validate_snapshot(*read_m5(args.data, cfg.data), cfg)
            print(json.dumps({"contract": prep["contract"].as_dict(),
                              "cleaning_log": prep["cleaning_log"].to_dict(orient="records")}, indent=2))
        elif args.cmd in ("run", "demo"):
            truth = None
            if args.cmd == "demo":
                sim = simulate_m5(cfg.simulation)
                frames, truth = (sim.sales, sim.calendar, sim.prices), sim.truth
            else:
                frames = read_m5(args.data, cfg.data)
            result = run(*frames, cfg, args.out, truth=truth)
            run_dir = write_artifacts(result, args.out)
            print(json.dumps(_summary(result, run_dir), indent=2))
    except DataContractError as exc:
        logging.error("data contract violation: %s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
