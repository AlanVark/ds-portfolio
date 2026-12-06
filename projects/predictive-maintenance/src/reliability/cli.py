"""Command line entry point: reliability {run,demo,validate,simulate-stream,rollback}."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import load_config
from .contracts import DataContractError, validate_ai4i, validate_cmapss, validate_rul_truth
from .io import load_all
from .pipeline import run, write_artifacts
from .production import ModelRegistry
from .stream import simulate_telemetry
from .synthetic import synth_ai4i, synth_cmapss

DEFAULT_CONFIG = "configs/default.yaml"
DEFAULT_DATA = "data/raw"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="reliability", description=__doc__)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="full pipeline on the real public datasets")
    r.add_argument("--data", default=DEFAULT_DATA, help="folder with ai4i2020/ and cmapss/")
    r.add_argument("--out", default="artifacts/runs")
    d = sub.add_parser("demo", help="full pipeline on seeded synthetic data (no downloads)")
    d.add_argument("--out", default="artifacts/runs")
    d.add_argument("--seed", type=int, default=0)
    v = sub.add_parser("validate", help="data-contract checks only (exit 2 on violation)")
    v.add_argument("--data", default=DEFAULT_DATA)
    s = sub.add_parser("simulate-stream", help="write simulated raw telemetry events to CSV")
    s.add_argument("--out", default="data/sim_telemetry.csv")
    b = sub.add_parser("rollback", help="re-activate the previous model version in a registry")
    b.add_argument("--registry", required=True)
    b.add_argument("--reason", required=True)
    return p


def synthetic_data(seed: int = 0) -> dict:
    """Synthetic stand-ins with the real schemas (used by `demo` and tests)."""
    tr, te, rul = synth_cmapss(40, 20, seed)
    return {"ai4i": synth_ai4i(6000, seed), "cm_train": tr, "cm_test": te, "cm_rul": rul,
            "source": "synthetic (AI4I-rule generator + simulated engines)"}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        cfg = load_config(args.config)
        if args.cmd in ("run", "demo"):
            data = load_all(args.data) if args.cmd == "run" else synthetic_data(args.seed)
            result = run(data, cfg, args.out)
            run_dir = write_artifacts(result, args.out)
            print(json.dumps({"run_id": result["run_id"], "artifacts": str(Path(run_dir)),
                              "gbm_pr_auc": result["ai4i"]["models"]["gbm"]["pr_auc"]["estimate"],
                              "gbm_test_rmse": result["cmapss"]["test"]["gbm"]["rmse"]["estimate"]},
                             indent=2))
        elif args.cmd == "validate":
            data = load_all(args.data)
            rep = {"ai4i": validate_ai4i(data["ai4i"]),
                   "cmapss_train": validate_cmapss(data["cm_train"], "cmapss_train", True),
                   "cmapss_test": validate_cmapss(data["cm_test"], "cmapss_test", False)}
            validate_rul_truth(data["cm_rul"], data["cm_test"])
            print(json.dumps(rep, indent=2))
        elif args.cmd == "simulate-stream":
            ev = simulate_telemetry(cfg.stream)["events"]
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            ev.to_csv(args.out, index=False)
            print(json.dumps({"written": args.out, "events": len(ev)}))
        elif args.cmd == "rollback":
            reg = ModelRegistry(args.registry)
            print(json.dumps({"active": reg.rollback(args.reason)}))
    except DataContractError as exc:
        logging.error("data contract violation: %s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
