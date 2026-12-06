"""Command line entry point: grounded-assistant {generate-data,validate,run,demo,ask,gates}."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import load_config
from .contracts import DataContractError
from .pipeline import build_assets, build_pipeline, run, write_artifacts
from .synth import generate_corpus, generate_tables

DEFAULT_CONFIG = "configs/default.yaml"
DEFAULT_LABELS = "data/labels/human_labels.jsonl"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="grounded-assistant", description="Grounded analytics assistant CLI")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate-data", help="write the synthetic corpus, raw tables and benchmark")
    g.add_argument("--out", default="data/synthetic")
    v = sub.add_parser("validate", help="clean + run data contracts only")
    v.add_argument("--data", default=None, help="directory with corpus/, tables/ and benchmark.jsonl")
    for name in ("run", "demo"):
        r = sub.add_parser(name, help="evaluate all pipelines and write a versioned run folder"
                           if name == "run" else "synthesise data in memory, then run")
        if name == "run":
            r.add_argument("--data", required=True)
        r.add_argument("--out", default="artifacts/runs")
        r.add_argument("--labels", default=DEFAULT_LABELS)
        r.add_argument("--work", default=None, help="scratch directory for the read-only warehouse")
    a = sub.add_parser("ask", help="ask one question (read-only)")
    a.add_argument("question")
    a.add_argument("--role", default="analyst", choices=["analyst", "finance"])
    a.add_argument("--pipeline", default="hybrid")
    a.add_argument("--data", default=None)
    gt = sub.add_parser("gates", help="print release-gate results of a finished run (exit 1 if blocked)")
    gt.add_argument("--run", required=True, help="path to a run folder")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        cfg = load_config(args.config)
        if args.cmd == "generate-data":
            from .benchmark import build_benchmark, write_benchmark
            from .corpus import clean_tables

            out = Path(args.out)
            (out / "corpus").mkdir(parents=True, exist_ok=True)
            for fname, text in generate_corpus():
                (out / "corpus" / fname).write_bytes(text.encode("utf-8"))
            raw = generate_tables(cfg.synthetic)
            (out / "tables").mkdir(exist_ok=True)
            for name, df in raw.items():
                df.to_csv(out / "tables" / f"{name}.csv", index=False)
            clean, _ = clean_tables(raw)
            write_benchmark(build_benchmark(clean, cfg), out / "benchmark.jsonl")
            print(json.dumps({"written": str(out)}))
        elif args.cmd == "validate":
            assets = build_assets(cfg, args.data)
            print(json.dumps({"corpus": assets.corpus.log, "tables": assets.table_log,
                              "table_contract": assets.table_contract, "n_cases": len(assets.cases),
                              "quarantined": assets.corpus.quarantined}, indent=2, default=str))
        elif args.cmd in ("run", "demo"):
            assets = build_assets(cfg, getattr(args, "data", None), args.work)
            result = run(cfg, labels_path=args.labels, assets=assets)
            run_dir = write_artifacts(result, args.out, assets.cases)
            hp, split = result["headline"]["pipeline"], result["headline"]["split"]
            s = result["pipelines"][hp]["summary"][split]
            print(json.dumps({"run_id": result["run_id"], "headline_pipeline": hp, "split": split,
                              "answer_accuracy": s["answer_accuracy"],
                              "release_passed": result["gates"][hp]["passed"],
                              "artifacts": str(run_dir)}, indent=2))
        elif args.cmd == "ask":
            assets = build_assets(cfg, args.data)
            assistant = build_pipeline(args.pipeline, assets, cfg)
            turn = assistant.ask(args.question, args.role)
            assistant.close()
            print(turn.response.model_dump_json(indent=2))
        elif args.cmd == "gates":
            res = json.loads((Path(args.run) / "results.json").read_text(encoding="utf-8"))
            hp = res["headline"]["pipeline"]
            print(json.dumps(res["gates"][hp], indent=2))
            return 0 if res["gates"][hp]["passed"] else 1
    except DataContractError as exc:
        logging.error("data contract violation: %s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
