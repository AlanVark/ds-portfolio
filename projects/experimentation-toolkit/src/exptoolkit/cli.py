"""Command line: exptoolkit {plan,select,validate,analyze,demo,simulate}.

Exit codes: 0 ok, 2 data-contract violation, 3 design refused by the test selector.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import __version__
from .config import load_config
from .data import DataContractError, clean_experiment, load_experiment_csv, validate_experiment
from .pipeline import run_analysis, write_artifacts, write_validation
from .planning import build_plan, render_plan_markdown
from .results import DesignError
from .selector import select_all
from .simulate import simulate_hillstrom_like
from .validation import run_validation

DEFAULT_CONFIG = "configs/default.yaml"
DEFAULT_DATA = "data/raw/hillstrom.csv"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="exptoolkit", description="Experiment design and analysis toolkit")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan", help="write a preregistration-style plan (power, MDE, duration, analysis)")
    pl.add_argument("--out", default="reports/preregistration.md")
    sub.add_parser("select", help="print the test selector's recommendation for every metric")
    v = sub.add_parser("validate", help="cleaning + data-contract checks only")
    v.add_argument("--data", default=DEFAULT_DATA)
    a = sub.add_parser("analyze", help="analyse a finished experiment -> immutable run folder")
    a.add_argument("--data", default=DEFAULT_DATA)
    a.add_argument("--out", default="artifacts/runs")
    d = sub.add_parser("demo",
                       help="simulate a Hillstrom-schema experiment with known effects and analyse it")
    d.add_argument("--out", default="artifacts/runs")
    d.add_argument("--n", type=int, default=6000)
    d.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("simulate", help="run the Monte Carlo validation suite")
    s.add_argument("--out", default="artifacts/validation")
    s.add_argument("--reps", type=int, default=None, help="override null-scenario replicates")
    return p


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns the process exit code."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = load_config(args.config)
    try:
        if args.cmd == "plan":
            plan = build_plan(cfg.experiment)
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(render_plan_markdown(plan), encoding="utf-8")
            print(json.dumps({"written": str(out), "n_total": plan["n_total"],
                              "runtime_days": plan["runtime_days"], "refused": plan["refused"]}, indent=2))
            if plan["refused"]:
                return 3
        elif args.cmd == "select":
            recs = [r.as_dict() for r in select_all(cfg.experiment)]
            print(json.dumps(recs, indent=2))
            if any(r["status"] == "refuse" for r in recs):
                return 3
        elif args.cmd == "validate":
            raw = load_experiment_csv(args.data)
            clean, clog = clean_experiment(raw, cfg.analysis)
            rep = validate_experiment(raw, clean, cfg.analysis)
            print(json.dumps({"contract": rep.as_dict(), "cleaning_log": clog}, indent=2))
        elif args.cmd in ("analyze", "demo"):
            if args.cmd == "analyze":
                raw, source = load_experiment_csv(args.data), Path(args.data).name
            else:
                raw = simulate_hillstrom_like(args.n, args.seed)
                source = f"synthetic Hillstrom-schema data (n={args.n}, seed={args.seed})"
            result = run_analysis(raw, cfg, source)
            run_dir, written = write_artifacts(result, args.out)
            print(json.dumps({"run_id": result["run_id"], "artifacts": str(run_dir), "written": written,
                              "srm_p": result["srm"]["p_value"],
                              "significant": [f"{e['arm']}/{e['metric']}" for e in result["effects"]
                                              if e.get("significant_adjusted")]}, indent=2))
        elif args.cmd == "simulate":
            vc = cfg.validation if args.reps is None else cfg.validation.model_copy(
                update={"reps": args.reps})
            val = run_validation(vc, __version__)
            vdir = write_validation(val, args.out)
            print(json.dumps({"validation_id": val["validation_id"], "artifacts": str(vdir),
                              "summary": val["summary"]}, indent=2))
    except DataContractError as exc:
        logging.error("data contract violation: %s", exc)
        return 2
    except DesignError as exc:
        logging.error("design refused: %s", exc)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
