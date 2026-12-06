"""Command line entry point: causal-impact {simulate,validate,estimate,demo,montecarlo,hillstrom}."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from .cleaning import clean_panel, cleaning_summary
from .config import load_config
from .contracts import DataContractError, validate_panel
from .hillstrom import hillstrom_rows, hillstrom_validation, read_hillstrom
from .io import read_panel, write_panel
from .montecarlo import monte_carlo
from .pipeline import run, write_artifacts
from .simulate import simulate_panel

DEFAULT_CONFIG = "configs/default.yaml"
SCENARIOS = ["parallel", "null", "violated_trend"]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="causal-impact",
                                description="Causal impact of staggered policy rollouts.")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate", help="write a synthetic panel with known effects")
    s.add_argument("--out", default="data/sim_panel.csv")
    s.add_argument("--scenario", choices=SCENARIOS)
    s.add_argument("--dirty", type=int, help="inject N bad records per cleaning rule")

    v = sub.add_parser("validate", help="run cleaning + data-contract checks only")
    v.add_argument("--data", required=True)

    e = sub.add_parser("estimate", help="clean, validate, estimate, diagnose and write artifacts")
    e.add_argument("--data", required=True)
    e.add_argument("--out", default="artifacts/runs")
    e.add_argument("--hillstrom", help="optional Hillstrom CSV for the real-data validation section")

    dm = sub.add_parser("demo", help="simulate + estimate end to end")
    dm.add_argument("--out", default="artifacts/runs")
    dm.add_argument("--scenario", choices=SCENARIOS)
    dm.add_argument("--dirty", type=int, help="inject N bad records per cleaning rule")
    dm.add_argument("--hillstrom", help="optional Hillstrom CSV for the real-data validation section")

    m = sub.add_parser("montecarlo", help="bias / RMSE / CI coverage over replicates")
    m.add_argument("--reps", type=int, default=100)
    m.add_argument("--n-boot", type=int, default=199)
    m.add_argument("--no-cross-section", action="store_true")

    h = sub.add_parser("hillstrom", help="RCT benchmark vs observational estimators on Hillstrom")
    h.add_argument("--data", help="Hillstrom CSV (default: hillstrom.path in the config)")
    h.add_argument("--out", default="artifacts/hillstrom")
    h.add_argument("--n-boot", type=int)
    return p


def _sim_overrides(cfg, args):
    upd = {}
    if getattr(args, "scenario", None):
        upd["scenario"] = args.scenario
    if getattr(args, "dirty", None) is not None:
        upd["dirty_records"] = args.dirty
    if upd:
        cfg = cfg.model_copy(update={"simulation": cfg.simulation.model_copy(update=upd)})
    return cfg


def _write_hillstrom(res: dict, raw: pd.DataFrame, out: str) -> Path:
    from .report import hillstrom_png  # matplotlib only when writing charts

    digest = hashlib.sha256(pd.util.hash_pandas_object(raw, index=False).to_numpy().tobytes())
    meta = {k: res[k] for k in ("selection", "n_boot", "alpha")}
    digest.update(json.dumps(meta, sort_keys=True).encode())
    run_dir = Path(out) / f"hillstrom_{digest.hexdigest()[:12]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "hillstrom_validation.json").write_text(
        json.dumps(res, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
        encoding="utf-8")
    pd.DataFrame(hillstrom_rows(res)).to_csv(run_dir / "hillstrom_validation.csv", index=False)
    (run_dir / "hillstrom_validation.png").write_bytes(hillstrom_png(res))
    return run_dir


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Exit codes: 0 ok, 2 data contract violation."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = _sim_overrides(load_config(args.config), args)
    try:
        if args.cmd == "simulate":
            path = write_panel(simulate_panel(cfg.simulation), args.out)
            print(json.dumps({"written": str(path)}))
        elif args.cmd == "validate":
            raw = read_panel(args.data)
            clean, clog = clean_panel(raw, cfg.data, cfg.cleaning) if cfg.cleaning.enabled else (raw, [])
            rep = validate_panel(clean, cfg.data, cfg.estimation)
            print(json.dumps({"cleaning": {"log": clog, **cleaning_summary(clog, len(raw), len(clean))},
                              "contract": rep.as_dict()}, indent=2))
        elif args.cmd in ("estimate", "demo"):
            df = read_panel(args.data) if args.cmd == "estimate" else simulate_panel(cfg.simulation)
            hs = read_hillstrom(args.hillstrom) if args.hillstrom else None
            result = run(df, cfg, hillstrom_df=hs)
            run_dir = write_artifacts(result, args.out)
            print(json.dumps({"run_id": result["run_id"], "decision": result["decision"]["decision"],
                              "att": result["overall"], "artifacts": str(Path(run_dir))}, indent=2))
        elif args.cmd == "montecarlo":
            print(json.dumps(monte_carlo(cfg, args.reps, args.n_boot,
                                         cross_section=not args.no_cross_section), indent=2))
        elif args.cmd == "hillstrom":
            raw = read_hillstrom(args.data or cfg.hillstrom.path)
            res = hillstrom_validation(raw, cfg.hillstrom, cfg.estimation.alpha, n_boot=args.n_boot)
            run_dir = _write_hillstrom(res, raw, args.out)
            summary = {o: {m: round(e["bias"], 5) for m, e in r["estimators"].items()}
                       for o, r in res["outcomes"].items()}
            print(json.dumps({"bias_vs_benchmark": summary, "artifacts": str(run_dir)}, indent=2))
    except DataContractError as exc:
        logging.error("data contract violation: %s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
