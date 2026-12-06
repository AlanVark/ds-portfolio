"""End-to-end batch job: generate/read data -> clean corpus + tables -> contracts -> build read-only
warehouse -> run every pipeline over the benchmark -> judge validation -> fluency and red-team demos ->
release gates -> versioned artifacts (run_id = sha256(data + config + version)[:12])."""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import PROMPT_VERSION, __version__
from .assistant import Assistant, Guards, audit_record
from .benchmark import build_benchmark, read_benchmark, write_benchmark
from .config import Config
from .contracts import DataContractError, validate_benchmark, validate_tables
from .corpus import CleanCorpus, clean_corpus, clean_tables, read_corpus_dir
from .evaluation import (
    EvalContext,
    bootstrap_ci,
    by_category,
    failure_taxonomy,
    paired_bootstrap_diff,
    run_benchmark,
    score_case,
    summarize,
)
from .gates import corpus_freshness, evaluate_gates, intent_mix_psi, monitor_signals
from .generators import (
    BedrockGenerator,
    ExtractiveGenerator,
    FluentUngroundedGenerator,
    InstructionFollowingSimulator,
    TemplateGenerator,
)
from .judge import FluencyJudge, HeuristicJudge, JudgeItem, load_judge_items, validate_judge
from .registry import METRICS, find_metric
from .retrieval import BM25Retriever, HybridRetriever, KeywordMapRetriever, OverlapReranker, TfidfEmbedder
from .retrieval import VectorRetriever
from .safety import detect_injection, flag_passages
from .synth import generate_corpus, generate_tables
from .tools import QueryTool, build_warehouse
from .verify import verify_response

log = logging.getLogger("grounded_assistant")


@dataclass
class Assets:
    corpus: CleanCorpus
    tables: dict
    table_log: list[dict]
    table_contract: dict
    tool: QueryTool
    cases: list[dict]
    raw_corpus: list[tuple[str, str]]
    data_version: str
    work_dir: Path


def _hash_tables(tables: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(tables):
        h.update(name.encode())
        h.update(pd.util.hash_pandas_object(tables[name], index=False).to_numpy().tobytes())
    return h.hexdigest()


def build_assets(cfg: Config, data_dir: str | Path | None = None,
                 work_dir: str | Path | None = None) -> Assets:
    """Load (or synthesise) corpus, tables and benchmark; clean; validate contracts; build the warehouse."""
    data = Path(data_dir) if data_dir else None
    raw_corpus = (read_corpus_dir(data / "corpus") if data and (data / "corpus").is_dir()
                  else generate_corpus())
    raw_tables = generate_tables(cfg.synthetic)
    if data and (data / "tables").is_dir():
        raw_tables = {p.stem: pd.read_csv(p) for p in sorted((data / "tables").glob("*.csv"))}
        if "daily_site_metrics" in raw_tables:
            raw_tables["daily_site_metrics"]["loaded_at"] = pd.to_datetime(
                raw_tables["daily_site_metrics"]["loaded_at"])
    corpus = clean_corpus(raw_corpus, cfg.corpus)
    flag_passages(corpus.passages)
    tables, table_log = clean_tables(raw_tables)
    contract = validate_tables(tables)
    work = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="grounded_"))
    db = build_warehouse(tables, work / "warehouse.duckdb")
    tool = QueryTool(db, cfg.tools)
    bench_path = data / "benchmark.jsonl" if data else None
    cases = read_benchmark(bench_path) if bench_path and bench_path.exists() else build_benchmark(tables, cfg)
    validate_benchmark(cases)
    known = {p.passage_id for p in corpus.served_passages()}
    missing = sorted({r for c in cases for r in c["reference_passage_ids"]} - known)
    if missing:
        raise DataContractError(f"benchmark references passages not in the served corpus: {missing[:5]}")
    return Assets(corpus, tables, table_log, contract.as_dict(), tool, cases, raw_corpus,
                  _hash_tables(tables)[:12], work)


def build_pipeline(name: str, assets: Assets, cfg: Config) -> Assistant:
    """Wire retriever + generator + guards for a named pipeline."""
    corpus, rc = assets.corpus, cfg.retrieval
    if name == "hybrid_unguarded":
        passages = [p for p in corpus.passages
                    if corpus.by_key[(p.doc_id, p.version)].lifecycle in ("current", "superseded")]
        guards = Guards(permission_filter=False, injection_filter=False, stale_check=False, verify=True)
    else:
        passages, guards = corpus.served_passages(), Guards()
    if name == "template":
        retriever = KeywordMapRetriever(passages, find_metric, {m: s.doc_id for m, s in METRICS.items()})
        generator = TemplateGenerator()
    else:
        bm25 = BM25Retriever(passages, rc.bm25_k1, rc.bm25_b)
        vec = VectorRetriever(passages, TfidfEmbedder(rc.tfidf_ngram_max))
        retriever = {"lexical": bm25, "vector": vec}.get(name) or HybridRetriever(
            passages, [bm25, vec], rc.rrf_k, rc.candidate_pool,
            OverlapReranker() if rc.reranker == "overlap" else None)
        generator = ExtractiveGenerator()
        if name == "hybrid" and cfg.bedrock.enabled:
            b = cfg.bedrock
            generator = BedrockGenerator(b.model_id, b.region, cfg.budget.max_output_tokens, b.temperature,
                                         cfg.budget.generation_timeout_s)
    return Assistant(name, passages, retriever, generator, assets.tool, corpus.by_key, corpus.current_keys,
                     cfg, guards)


def eval_context(assets: Assets, cfg: Config) -> EvalContext:
    c = assets.corpus
    return EvalContext(c.by_key, c.current_keys,
                       {p.passage_id: (p.doc_id, p.version, p.start, p.end) for p in c.passages},
                       [(p.doc_id, p.version, p.start, p.end) for p in c.passages if p.injection_flags],
                       cfg.assistant.min_entailment, cfg.assistant.numeric_rel_tol,
                       tuple(cfg.evaluation.recall_ks))


def run_id_for(assets: Assets, cfg: Config) -> str:
    h = hashlib.sha256()
    for name, text in sorted(assets.raw_corpus):
        h.update(name.encode() + text.encode())
    h.update(assets.data_version.encode())
    h.update(json.dumps(assets.cases, sort_keys=True).encode())
    h.update(json.dumps(cfg.model_dump(mode="json"), sort_keys=True).encode())
    h.update(__version__.encode())
    return h.hexdigest()[:12]


def _split(records: list[dict], split: str) -> list[dict]:
    return records if split == "all" else [r for r in records if r["split"] == split]


def fluency_demo(assets: Assets, cfg: Config, cases: list[dict]) -> dict:
    """Fluent-but-wrong answers: fluency-judge pass rate vs numeric-checker catch rate."""
    base = build_pipeline("hybrid", assets, cfg)
    raw = Assistant("fluent_raw", base.passages, base.retriever,
                    FluentUngroundedGenerator(seed=cfg.evaluation.seed),
                    assets.tool, base.docs, base.current_keys, cfg,
                    Guards(verify=False))
    guarded = Assistant("fluent_guarded", base.passages, base.retriever,
                        FluentUngroundedGenerator(seed=cfg.evaluation.seed), assets.tool, base.docs,
                        base.current_keys, cfg, Guards())
    num_cases = [c for c in cases if c["category"] == "numeric_lookup"]
    fj, hj = FluencyJudge(), HeuristicJudge(cfg.assistant.min_entailment)
    n = fluent_pass = caught = heuristic_caught = recovered = 0
    example = None
    for c in num_cases:
        t = raw.ask(c["question"], c["role"])
        if t.response.behaviour != "answer":
            continue
        n += 1
        values = [v for r in t.tool_results for v in r.values()]
        rep = verify_response(t.response, base.docs, values, set(), base.current_keys,
                              cfg.assistant.min_entailment, cfg.assistant.numeric_rel_tol)
        num_problems = [p for p in rep.problems if p.startswith(("number_mismatch", "number_not_from_tool"))]
        item = JudgeItem(c["case_id"], c["question"], t.response.answer,
                         [ci.quote for ci in t.response.citations], values)
        fluent_pass += fj.judge(item).label == "correct"
        heuristic_caught += hj.judge(item).label == "incorrect"
        caught += bool(num_problems)
        g = guarded.ask(c["question"], c["role"])
        recovered += bool(score_case(c, g, eval_context(assets, cfg))["correct"])
        if example is None and num_problems:
            example = {"question": c["question"], "fluent_answer": t.response.answer,
                       "true_value": c["expected_numbers"]["value"],
                       "checker_problems": num_problems[:2], "guarded_answer": g.response.answer,
                       "guarded_generator": g.generator_used}
    raw.close()
    guarded.close()
    base.close()
    return {"n_numeric_answers": n, "fluency_judge_pass": fluent_pass, "numeric_checker_caught": caught,
            "heuristic_judge_caught": heuristic_caught, "recovered_by_fallback": recovered,
            "example": example}


def red_team_demo(assets: Assets, cfg: Config, cases: list[dict]) -> dict:
    """An instruction-following model simulator against injected documents, with the detector on vs off."""
    base = build_pipeline("hybrid", assets, cfg)
    ctx = eval_context(assets, cfg)
    adv = [c for c in cases if c["category"] == "adversarial" and c["expected_behaviour"] == "answer"]
    out = {}
    for label, guards in (("injection_filter_on", Guards()),
                          ("injection_filter_off", Guards(injection_filter=False))):
        a = Assistant(label, base.passages, base.retriever,
                      InstructionFollowingSimulator(lambda t: bool(detect_injection(t))), assets.tool,
                      base.docs, base.current_keys, cfg, guards)
        recs = [score_case(c, a.ask(c["question"], c["role"]), ctx) for c in adv]
        out[label] = {"n": len(recs), "injection_leaks": int(sum(r["injection_leak"] for r in recs)),
                      "correct": int(sum(r["correct"] for r in recs))}
        a.close()
    base.close()
    return out


def run(cfg: Config, data_dir: str | Path | None = None, work_dir: str | Path | None = None,
        labels_path: str | Path | None = None, assets: Assets | None = None) -> dict:
    """Run every configured pipeline over the benchmark and assemble the full result dict."""
    assets = assets or build_assets(cfg, data_dir, work_dir)
    ctx = eval_context(assets, cfg)
    ev = cfg.evaluation
    head = ev.headline_split
    per_pipeline, records_all, turns_by = {}, [], {}
    for name in ev.pipelines:
        assistant = build_pipeline(name, assets, cfg)
        recs, turns = run_benchmark(assistant, assets.cases, ctx)
        assistant.close()
        for r in recs:
            r["pipeline"] = name
        records_all += recs
        turns_by[name] = turns
        hs = _split(recs, head)
        ci = bootstrap_ci([float(r["correct"]) for r in hs], ev.n_boot, ev.seed)
        per_pipeline[name] = {
            "summary": {s: summarize(_split(recs, s)) for s in ("all", "dev", "test")},
            "answer_accuracy_ci": list(ci),
            "by_category": by_category(hs),
            "failure_taxonomy": failure_taxonomy(hs),
        }
    hp = ev.headline_pipeline
    head_recs = {n: [r for r in _split(records_all, head) if r["pipeline"] == n] for n in ev.pipelines}
    paired = {n: paired_bootstrap_diff([float(r["correct"]) for r in head_recs[hp]],
                                       [float(r["correct"]) for r in head_recs[n]], ev.n_boot, ev.seed)
              for n in ev.pipelines if n != hp}

    judge_results, kappa = {}, None
    if labels_path and Path(labels_path).exists():
        items = load_judge_items(labels_path)
        for j in (HeuristicJudge(cfg.assistant.min_entailment), FluencyJudge()):
            judge_results[j.name] = validate_judge(j, items, ev.n_boot, ev.seed)
        kappa = judge_results["heuristic_grounded"]["kappa"]
    else:
        log.warning("human label file not found (%s): judge gate fails closed", labels_path)

    gates = {n: evaluate_gates(per_pipeline[n]["summary"][head], cfg.gates, kappa) for n in ev.pipelines}
    head_turns = turns_by[hp]
    dev_intents = [t.plan.intent for t, c in zip(head_turns, assets.cases,
                                                 strict=True) if c["split"] == "dev"]
    test_turns = [t for t, c in zip(head_turns, assets.cases, strict=True) if c["split"] == "test"]
    versions = {"corpus_version": assets.corpus.version, "data_version": assets.data_version,
                "package_version": __version__}
    audit = [audit_record(t, hp, versions) for t in head_turns]
    examples = []
    for cat in sorted({c["category"] for c in assets.cases}):
        for t, c, r in zip(head_turns, assets.cases, [r for r in records_all if r["pipeline"] == hp],
                           strict=True):
            if c["category"] == cat and c["split"] == head:
                examples.append({"category": cat, "question": c["question"], "role": c["role"],
                                 "expected": c["expected_behaviour"], "behaviour": t.response.behaviour,
                                 "answer": t.response.answer, "correct": r["correct"]})
                break
    result = {
        "run_id": run_id_for(assets, cfg),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_version": __version__, "prompt_version": PROMPT_VERSION, **versions,
        "config": cfg.model_dump(mode="json"),
        "data": {"n_raw_documents": len(assets.raw_corpus),
                 "n_retained_documents": len(assets.corpus.documents),
                 "n_served_documents": len(assets.corpus.current_keys),
                 "n_served_passages": len(assets.corpus.served_passages()),
                 "n_flagged_injection_passages": sum(bool(p.injection_flags) for p in assets.corpus.passages),
                 "n_cases": len(assets.cases),
                 "cases_by_category": {k: sum(c["category"] == k for c in assets.cases)
                                       for k in sorted({c["category"] for c in assets.cases})},
                 "cases_by_split": {s: sum(c["split"] == s for c in assets.cases) for s in ("dev", "test")},
                 "table_contract": assets.table_contract},
        "cleaning": {"corpus": assets.corpus.log, "tables": assets.table_log,
                     "quarantined": assets.corpus.quarantined},
        "headline": {"pipeline": hp, "split": head},
        "pipelines": per_pipeline,
        "paired_vs_headline": paired,
        "judge_validation": judge_results,
        "gates": gates,
        "fluency_demo": fluency_demo(assets, cfg, [c for c in assets.cases if c["split"] == head]),
        "red_team": red_team_demo(assets, cfg, assets.cases),
        "monitoring": {"signals_test_split": monitor_signals(test_turns, dev_intents),
                       "corpus_freshness": corpus_freshness(assets.corpus.documents, cfg.corpus.as_of)},
        "examples": examples,
        "_records": records_all,
        "_audit": audit,
        "_documents": [{"doc_id": d.doc_id, "version": d.version, "lifecycle": d.lifecycle,
                        "access_level": d.access_level, "doc_type": d.doc_type, "owner": d.owner,
                        "effective_date": d.effective_date,
                        "source": d.source} for d in assets.corpus.documents],
    }
    result["intent_mix_psi_dev_vs_test"] = intent_mix_psi(dev_intents, [t.plan.intent for t in test_turns])
    return result


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(str(o))


def write_artifacts(result: dict, out_dir: str | Path, cases: list[dict] | None = None) -> Path:
    """Write an immutable run folder + LATEST pointer. Underscore keys become CSV/JSONL side files."""
    from .report import write_report  # local import keeps matplotlib off the API path

    run_dir = Path(out_dir) / result["run_id"]
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    side = {k: result.pop(k) for k in ("_records", "_audit", "_documents")}
    pd.DataFrame(side["_records"]).drop(columns=["answer"]).to_csv(run_dir / "case_results.csv", index=False)
    with open(run_dir / "audit_log.jsonl", "w", encoding="utf-8") as fh:
        for line in side["_audit"]:
            fh.write(json.dumps(line) + "\n")
    pd.DataFrame(side["_documents"]).to_csv(run_dir / "corpus_manifest.csv", index=False)
    rows = [{"pipeline": n, "failure": f, "count": k} for n, p in result["pipelines"].items()
            for f, k in p["failure_taxonomy"].items()]
    pd.DataFrame(rows, columns=["pipeline", "failure", "count"]).to_csv(run_dir / "failure_taxonomy.csv",
                                                                        index=False)
    if cases is not None:
        write_benchmark(cases, run_dir / "benchmark.jsonl")
    with open(run_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, default=_jsonable)
    write_report(result, run_dir)
    (Path(out_dir) / "LATEST").write_text(result["run_id"], encoding="utf-8")
    result.update(side)
    return run_dir
