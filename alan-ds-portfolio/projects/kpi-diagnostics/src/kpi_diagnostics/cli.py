"""Command line entry point: kpi-diagnostics {simulate,validate,run,demo,calibrate}."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .anomaly import false_alert_rate, injected_recall, score_site_days
from .cleaning import clean
from .config import DataConfig, load_config
from .contracts import DataContractError, validate_inputs
from .io import read_inputs, read_truth, write_inputs
from .metrics import MetricStore, load_metrics, select_metric
from .pipeline import run, write_artifacts
from .simulate import simulate_dataset

DEFAULT_CONFIG = "configs/default.yaml"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kpi-diagnostics", description=__doc__)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate", help="write synthetic inputs (facts, sites, events, truth) to a folder")
    s.add_argument("--out", default="data/synthetic")
    s.add_argument("--scenario", choices=["planted", "clean"])
    v = sub.add_parser("validate", help="data contract checks only")
    v.add_argument("--data", required=True, help="folder with facts.csv(.gz), sites.csv, events.csv")
    r = sub.add_parser("run", help="scheduled batch: diagnose one snapshot and write artifacts")
    r.add_argument("--data", required=True)
    r.add_argument("--out", default="artifacts/runs")
    r.add_argument("--snapshot", help="override data.snapshot_ts (ISO-8601 with timezone)")
    d = sub.add_parser("demo", help="simulate + run end to end, with truth recovery checks")
    d.add_argument("--out", default="artifacts/runs")
    c = sub.add_parser("calibrate", help="false-alert rate of the daily detector on clean synthetic data")
    c.add_argument("--seeds", type=int, default=5)
    return p


def main(argv: list[str] | None = None) -> int:
    """Run a subcommand. Exit codes: 0 ok, 2 data contract violation, 3 recovery gate failed (demo)."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = load_config(args.config)
    if getattr(args, "scenario", None):
        cfg = cfg.model_copy(update={"simulation": cfg.simulation.model_copy(
            update={"scenario": args.scenario})})
    if getattr(args, "snapshot", None):
        cfg = cfg.model_copy(update={"data": cfg.data.model_copy(update={
            "snapshot_ts": DataConfig.model_validate({"snapshot_ts": args.snapshot}).snapshot_ts})})
    try:
        if args.cmd == "simulate":
            sim = simulate_dataset(cfg)
            path = write_inputs(sim.facts, sim.sites, sim.events, args.out, sim.truth or None)
            print(json.dumps({"written": str(path), "rows": len(sim.facts)}))
        elif args.cmd == "validate":
            rep = validate_inputs(*read_inputs(args.data))
            print(json.dumps(rep.as_dict(), indent=2))
        elif args.cmd in ("run", "demo"):
            if args.cmd == "run":
                facts, sites, events = read_inputs(args.data)
                truth = read_truth(args.data)
            else:
                sim = simulate_dataset(cfg)
                facts, sites, events, truth = sim.facts, sim.sites, sim.events, sim.truth
            result = run(facts, sites, events, cfg, truth)
            run_dir = write_artifacts(result, args.out)
            h = result["headline"]
            print(json.dumps({"run_id": result["run_id"], "snapshot_id": result["snapshot"]["snapshot_id"],
                              "change": round(h["change"], 4), "change_pct": round(h["change_pct"], 4),
                              "alert_severity": result["alert"]["severity"],
                              "validation_passed": result.get("validation", {}).get("passed"),
                              "artifacts": str(Path(run_dir))}, indent=2))
            if args.cmd == "demo" and not result.get("validation", {}).get("passed", False):
                logging.error("synthetic truth recovery gate failed")
                return 3
        elif args.cmd == "calibrate":
            m = select_metric(load_metrics(cfg.data.metrics_file), cfg.data.metric, cfg.data.metric_version)
            rows = []
            for seed in range(args.seeds):
                c = cfg.model_copy(update={
                    "simulation": cfg.simulation.model_copy(update={
                        "scenario": "clean", "seed": seed, "n_days": cfg.anomaly.calibration_days}),
                    "data": cfg.data.model_copy(update={"snapshot_ts": None})})
                sim = simulate_dataset(c)
                st = MetricStore(clean(sim.facts, sim.sites, c.data).daily)
                st.compile(m)
                ds = st.daily_site(m)
                sc = score_site_days(ds, cfg.anomaly)
                rows.append({"seed": seed, "adjusted": false_alert_rate(sc),
                             "seasonal_naive": false_alert_rate(sc, "alert_seasonal_naive",
                                                                "z_seasonal_naive"),
                             "unadjusted": false_alert_rate(sc, "alert_unadjusted", "z_unadjusted"),
                             "recall": [injected_recall(ds, cfg.anomaly, x, seed=seed)
                                        for x in (0.08, 0.12, 0.20)]})
            n = sum(r["adjusted"]["scored_site_days"] for r in rows)
            k = sum(r["adjusted"]["alerts"] for r in rows)
            n_u = sum(r["unadjusted"]["scored_site_days"] for r in rows)
            k_u = sum(r["unadjusted"]["alerts"] for r in rows)
            n_s = sum(r["seasonal_naive"]["scored_site_days"] for r in rows)
            k_s = sum(r["seasonal_naive"]["alerts"] for r in rows)
            recall = {f"lift_{x['lift']:.2f}": {
                "adjusted": float(sum(r["recall"][i]["recall_adjusted"] for r in rows) / len(rows)),
                "seasonal_naive": float(sum(r["recall"][i]["recall_seasonal_naive"] for r in rows)
                                        / len(rows)),
                "unadjusted": float(sum(r["recall"][i]["recall_unadjusted"] for r in rows) / len(rows))}
                for i, x in enumerate(rows[0]["recall"])}
            print(json.dumps({"seeds": args.seeds, "scored_site_days": n, "alerts": k, "rate": k / n,
                              "seasonal_naive_rate": k_s / n_s, "unadjusted_rate": k_u / n_u,
                              "mean_injected_recall": recall,
                              "se": (k / n * (1 - k / n) / n) ** 0.5,
                              "budget": cfg.anomaly.false_alert_budget,
                              "within_budget": k / n <= cfg.anomaly.false_alert_budget, "per_seed": rows},
                             indent=2))
    except DataContractError as exc:
        logging.error("data contract violation: %s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
