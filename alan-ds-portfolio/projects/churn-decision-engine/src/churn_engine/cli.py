"""Command line entry point: churn-engine {validate,run,demo,score,design}."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import load_config
from .contracts import DataContractError, validate_hillstrom, validate_raw_transactions
from .experiment import design_experiment
from .io import read_hillstrom, read_transactions
from .pipeline import run, write_artifacts
from .registry import RegistryError
from .scoring import score_with_registry
from .synthetic import simulate_hillstrom, simulate_transactions

DEFAULT_CONFIG = "configs/default.yaml"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="churn-engine", description=__doc__)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="data-contract checks on the raw transaction file")
    v.add_argument("--data")
    v.add_argument("--hillstrom")

    r = sub.add_parser("run", help="full pipeline on real data and write a versioned run folder")
    r.add_argument("--data", help="Online Retail II csv/csv.gz/xlsx (default: config data path)")
    r.add_argument("--hillstrom", help="Hillstrom csv (default: config path); use 'none' to skip uplift")
    r.add_argument("--out", default="artifacts/runs")
    r.add_argument("--no-charts", action="store_true")

    d = sub.add_parser("demo", help="same pipeline on seeded synthetic data (no download needed)")
    d.add_argument("--out", default="artifacts/runs")

    s = sub.add_parser("score", help="score a transaction file with a registered run")
    s.add_argument("--data", required=True)
    s.add_argument("--run-dir", required=True)
    s.add_argument("--out", default="scored.csv")

    e = sub.add_parser("design", help="sample size for the retention holdout test")
    e.add_argument("--p-churn", type=float, required=True)
    e.add_argument("--n-available", type=int, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    """CLI. Exit codes: 0 ok, 2 data contract / registry violation."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = load_config(args.config)
    try:
        if args.cmd == "validate":
            raw = read_transactions(args.data or cfg.data.transactions_path)
            out = {"transactions": validate_raw_transactions(raw).as_dict()}
            if args.hillstrom:
                out["hillstrom"] = validate_hillstrom(read_hillstrom(args.hillstrom),
                                                      cfg.uplift.treatment_arm,
                                                      cfg.uplift.control_arm)
            print(json.dumps(out, indent=2))
        elif args.cmd in ("run", "demo"):
            if args.cmd == "run":
                raw = read_transactions(args.data or cfg.data.transactions_path)
                hp = args.hillstrom or cfg.data.hillstrom_path
                hill = None if hp == "none" else read_hillstrom(hp)
                label = "UCI Online Retail II + Hillstrom (real, public)"
            else:
                raw = simulate_transactions(cfg.synthetic)
                hill = simulate_hillstrom(cfg.synthetic.n_hillstrom, cfg.synthetic.seed)
                label = "synthetic demo data"
            result = run(raw, cfg, hill, label)
            run_dir = write_artifacts(result, args.out, charts=not getattr(args, "no_charts", False))
            print(json.dumps({"run_id": result["run_id"], "champion": result["champion"],
                              "test_roc_auc": result["metrics"]["test"][result["champion"]]["roc_auc"],
                              "recommended": result["scoring"]["n_recommended"],
                              "status": result["scoring"]["status"],
                              "artifacts": str(Path(run_dir))}, indent=2))
        elif args.cmd == "score":
            scored, info = score_with_registry(read_transactions(args.data), args.run_dir, cfg)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            scored.to_csv(args.out, index=False)
            print(json.dumps(info, indent=2))
        elif args.cmd == "design":
            print(json.dumps(design_experiment(args.p_churn, cfg.experiment.relative_mde,
                                               cfg.experiment.alpha,
                                               cfg.experiment.power, cfg.decision.holdout_share,
                                               args.n_available), indent=2))
    except (DataContractError, RegistryError) as exc:
        logging.error("contract violation: %s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
