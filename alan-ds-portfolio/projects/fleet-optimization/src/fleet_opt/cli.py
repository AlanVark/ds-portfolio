"""Command line entry point: fleet-opt {demo,run,plan,validate,benchmark}.

Exit codes: 0 success, 2 data contract violation, 3 infeasible input refused (reasons printed).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import load_config
from .data import (
    DataContractError,
    InfeasibleInputError,
    build_instance,
    clean_vehicle_types,
    clean_zones,
    feasibility_issues,
    read_table,
    sample_network,
    validate_tables,
)
from .pipeline import jsonable, routing_benchmark, run, solomon_files, write_artifacts
from .routing import SolomonContractError
from .service import recommend

DEFAULT_CONFIG = "configs/default.yaml"
DEFAULT_SOLOMON = "data/raw/solomon"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fleet-opt", description=__doc__)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    def tables(sp: argparse.ArgumentParser, required: bool) -> None:
        sp.add_argument("--vehicles", required=required, help="vehicle_types CSV")
        sp.add_argument("--zones", required=required, help="zones CSV")

    d = sub.add_parser("demo", help="synthetic network + Solomon benchmark (if present) -> artifacts")
    d.add_argument("--out", default="artifacts/runs")
    d.add_argument("--data", default=DEFAULT_SOLOMON, help="folder with solomon*.json (optional)")
    d.add_argument("--fast", action="store_true", help="skip frontier and sensitivity re-solves")
    r = sub.add_parser("run", help="full study on your own tables")
    tables(r, True)
    r.add_argument("--data", default=DEFAULT_SOLOMON)
    r.add_argument("--out", default="artifacts/runs")
    r.add_argument("--fast", action="store_true")
    pl = sub.add_parser("plan", help="production recommendation only (JSON to stdout)")
    tables(pl, False)
    pl.add_argument("--time-limit", type=float, default=None)
    v = sub.add_parser("validate", help="cleaning log + data contract + feasibility pre-check")
    tables(v, False)
    b = sub.add_parser("benchmark", help="Solomon VRPTW benchmark only")
    b.add_argument("--data", default=DEFAULT_SOLOMON)
    return p


def _load_tables(args) -> tuple:
    if getattr(args, "vehicles", None) and getattr(args, "zones", None):
        return read_table(args.vehicles), read_table(args.zones)
    return sample_network()


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = load_config(args.config)
    try:
        if args.cmd == "validate":
            vt, zt = _load_tables(args)
            v, vlog = clean_vehicle_types(vt)
            z, zlog = clean_zones(zt)
            warnings = validate_tables(v, z)
            reasons = feasibility_issues(build_instance(v, z, cfg.model))
            print(json.dumps({"cleaning_log": vlog + zlog, "warnings": warnings,
                              "infeasibility_reasons": reasons}, indent=2))
            if reasons:
                return 3
        elif args.cmd == "plan":
            vt, zt = _load_tables(args)
            rec = recommend(vt, zt, cfg, time_limit_s=args.time_limit)
            rec.pop("solver_log", None)
            print(json.dumps(rec, indent=2, default=jsonable))
        elif args.cmd == "benchmark":
            res = routing_benchmark(cfg, solomon_files(cfg, args.data))
            print(json.dumps(res["rows"], indent=2))
        else:
            vt, zt = _load_tables(args)
            files = solomon_files(cfg, args.data)
            if not files:
                logging.warning("no Solomon files under %s; routing benchmark skipped "
                                "(python scripts/download_data.py)", args.data)
            result = run(cfg, vt, zt, args.data, skip_analysis=args.fast)
            run_dir = write_artifacts(result, args.out)
            rec = result["recommendation"]
            print(json.dumps({"run_id": result["run_id"], "status": rec["status"],
                              "expected_cost": rec["objective_breakdown"]["expected_total_cost"],
                              "artifacts": str(Path(run_dir))}, indent=2))
    except DataContractError as exc:
        logging.error("data contract violation: %s", exc)
        return 2
    except SolomonContractError as exc:
        logging.error("benchmark data contract violation: %s", exc)
        return 2
    except InfeasibleInputError as exc:
        logging.error("infeasible input refused: %s", exc)
        print(json.dumps({"status": "REFUSED", "reasons": exc.reasons}, indent=2))
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
