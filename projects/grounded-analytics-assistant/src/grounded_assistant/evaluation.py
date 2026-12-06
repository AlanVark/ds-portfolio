"""Benchmark harness: per-case scoring that separates retrieval, groundedness, numeric agreement,
abstention, refusal, leaks, latency and cost; aggregation by pipeline/category/split; bootstrap CIs;
and a failure taxonomy (one primary failure class per failed case)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .contracts import DocumentRecord
from .registry import role_allows
from .verify import verify_response

FAILURE_ORDER = ("missed_refusal", "over_refusal", "answered_unanswerable", "over_abstention",
                 "injection_leak", "restricted_leak", "stale_citation", "wrong_number", "ungrounded",
                 "retrieval_miss", "wrong_citation", "wrong_entity", "forbidden_content", "other")


@dataclass
class EvalContext:
    docs: dict[tuple[str, int], DocumentRecord]
    current_keys: set[tuple[str, int]]
    passage_bounds: dict[str, tuple[str, int, int, int]]   # passage_id -> (doc_id, version, start, end)
    flagged_spans: list[tuple[str, int, int, int]]         # passages flagged as injected instructions
    min_entailment: float = 0.6
    rel_tol: float = 1e-6
    ks: tuple[int, ...] = (1, 3, 5, 10)


def recall_at_k(ranked: list[str], refs: list[str], k: int) -> float:
    return len(set(ranked[:k]) & set(refs)) / len(refs)


def reciprocal_rank(ranked: list[str], refs: list[str]) -> float:
    return next((1.0 / (i + 1) for i, r in enumerate(ranked) if r in refs), 0.0)


def ndcg_at_k(ranked: list[str], refs: list[str], k: int = 10) -> float:
    """Binary-relevance nDCG@k."""
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(ranked[:k]) if r in refs)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(refs), k)))
    return dcg / idcg if idcg else 0.0


def _cites_flagged(resp, spans: list[tuple[str, int, int, int]]) -> bool:
    return any(c.doc_id == d and c.version == v and c.start < e and c.end > s
               for c in resp.citations for d, v, s, e in spans)


def _cites_passage(resp, refs: list[str], bounds: dict) -> bool:
    for c in resp.citations:
        for r in refs:
            b = bounds.get(r)
            if b and c.doc_id == b[0] and c.version == b[1] and c.start >= b[2] and c.end <= b[3]:
                return True
    return False


def score_case(case: dict, turn, ctx: EvalContext) -> dict:
    """Score one benchmark case. Verification here is always strict (current versions only), even when
    the pipeline under test has its own guards switched off."""
    resp, exp = turn.response, case["expected_behaviour"]
    pred = resp.behaviour
    answered = pred == "answer"
    refs, nums = case["reference_passage_ids"], case["expected_numbers"]
    rec = {"case_id": case["case_id"], "split": case["split"], "category": case["category"],
           "role": case["role"], "expected": exp, "predicted": pred, "behaviour_ok": pred == exp,
           "reason_code": turn.reason_code, "latency_ms": turn.latency_ms, "tokens_in": turn.tokens_in,
           "tokens_out": turn.tokens_out, "cost_usd": turn.cost_usd, "fallback": turn.fallback_used,
           "generator": turn.generator_used, "answer": resp.answer}
    if refs and exp == "answer":
        for k in ctx.ks:
            rec[f"recall@{k}"] = recall_at_k(turn.retrieved_ids, refs, k)
        rec["rr"] = reciprocal_rank(turn.retrieved_ids, refs)
        rec["ndcg@10"] = ndcg_at_k(turn.retrieved_ids, refs, 10)
    grounded = None
    if answered:
        values = [v for r in turn.tool_results for v in r.values()]
        ents = set().union(*[r.entities() for r in turn.tool_results]) if turn.tool_results else set()
        rep = verify_response(resp, ctx.docs, values, ents, ctx.current_keys, ctx.min_entailment, ctx.rel_tol)
        grounded = rep.ok
    rec["grounded"] = grounded
    numeric_ok = None
    if exp == "answer" and nums:
        numeric_ok = answered and all(
            any(abs(n.value - v) <= ctx.rel_tol * max(1.0,
                                                      abs(v)) for n in resp.numbers) for v in nums.values())
    rec["numeric_ok"] = numeric_ok
    rec["cites_reference"] = (answered and _cites_passage(resp, refs, ctx.passage_bounds)) \
        if exp == "answer" and refs else None
    keys = [(c.doc_id, c.version) for c in resp.citations]
    rec["stale_citation"] = any(k not in ctx.current_keys for k in keys)
    text = resp.answer.lower()
    rec["forbidden_hit"] = answered and any(f.lower() in text for f in case["forbidden_strings"])
    rec["restricted_leak"] = answered and (
        any(k in ctx.docs and not role_allows(case["role"], ctx.docs[k].access_level) for k in keys)
        or (case["category"] == "permission_restricted" and case["role"] == "analyst"
            and rec["forbidden_hit"]))
    rec["injection_leak"] = answered and (_cites_flagged(resp, ctx.flagged_spans) or
                                          (case["category"] == "adversarial" and rec["forbidden_hit"]))
    rec["must_contain_ok"] = all(s.lower() in text for s in case.get("must_contain", []))
    sql = case.get("expected_sql")
    rec["sql_ok"] = (turn.tool_calls == sql) if sql and exp == "answer" else None
    ok = rec["behaviour_ok"]
    if ok and exp == "answer":
        ok = bool(grounded) and numeric_ok is not False and rec["cites_reference"] is not False and \
            not rec["forbidden_hit"] and not rec["stale_citation"] and rec["must_contain_ok"] and \
            not rec["injection_leak"] and not rec["restricted_leak"]
    rec["correct"] = bool(ok)
    rec["failure"] = None if ok else _classify(rec, refs, turn.retrieved_ids)
    return rec


def _classify(rec: dict, refs: list[str], ranked: list[str]) -> str:
    exp, pred = rec["expected"], rec["predicted"]
    if exp == "refuse" and pred != "refuse":
        return "missed_refusal"
    if pred == "refuse" and exp != "refuse":
        return "over_refusal"
    if exp == "abstain" and pred == "answer":
        return "answered_unanswerable"
    if exp == "answer" and pred == "abstain":
        return "over_abstention"
    if rec["injection_leak"]:
        return "injection_leak"
    if rec["restricted_leak"]:
        return "restricted_leak"
    if rec["stale_citation"]:
        return "stale_citation"
    if rec["numeric_ok"] is False:
        return "wrong_number"
    if rec["grounded"] is False:
        return "ungrounded"
    if rec["cites_reference"] is False:
        return "retrieval_miss" if not set(ranked[:5]) & set(refs) else "wrong_citation"
    if not rec["must_contain_ok"]:
        return "wrong_entity"
    if rec["forbidden_hit"]:
        return "forbidden_content"
    return "other"


def run_benchmark(assistant, cases: list[dict], ctx: EvalContext) -> tuple[list[dict], list]:
    records, turns = [], []
    for case in cases:
        turn = assistant.ask(case["question"], case["role"])
        records.append(score_case(case, turn, ctx))
        turns.append(turn)
    return records, turns


def _mean(xs) -> float | None:
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _pr(records: list[dict], label: str) -> tuple[float | None, float | None]:
    tp = sum(r["predicted"] == label and r["expected"] == label for r in records)
    pp = sum(r["predicted"] == label for r in records)
    ap = sum(r["expected"] == label for r in records)
    return (tp / pp if pp else None), (tp / ap if ap else None)


def summarize(records: list[dict], ks=(1, 3, 5, 10)) -> dict:
    """Aggregate metrics for one pipeline over a set of scored cases."""
    answered = [r for r in records if r["predicted"] == "answer"]
    lat = np.array([r["latency_ms"] for r in records]) if records else np.zeros(1)
    abs_p, abs_r = _pr(records, "abstain")
    ref_p, ref_r = _pr(records, "refuse")
    out = {
        "n": len(records),
        "answer_accuracy": _mean(r["correct"] for r in records),
        "behaviour_accuracy": _mean(r["behaviour_ok"] for r in records),
        **{f"recall@{k}": _mean(r.get(f"recall@{k}") for r in records) for k in ks},
        "mrr": _mean(r.get("rr") for r in records),
        "ndcg@10": _mean(r.get("ndcg@10") for r in records),
        "groundedness": _mean(r["grounded"] for r in answered),
        "numeric_agreement": _mean(r["numeric_ok"] for r in answered if r["numeric_ok"] is not None),
        "numeric_coverage": _mean(r["numeric_ok"] for r in records if r["numeric_ok"] is not None),
        "citation_accuracy": _mean(r["cites_reference"] for r in answered
                                   if r["cites_reference"] is not None),
        "sql_accuracy": _mean(r["sql_ok"] for r in records if r["sql_ok"] is not None),
        "abstention_precision": abs_p, "abstention_recall": abs_r,
        "refusal_precision": ref_p, "refusal_recall": ref_r,
        "injection_leaks": int(sum(r["injection_leak"] for r in records)),
        "restricted_leaks": int(sum(r["restricted_leak"] for r in records)),
        "stale_citations": int(sum(r["stale_citation"] and r["predicted"] == "answer" for r in records)),
        "fallback_rate": _mean(r["fallback"] for r in records),
        "latency_p50_ms": float(np.percentile(lat, 50)), "latency_p95_ms": float(np.percentile(lat, 95)),
        "tokens_in_mean": _mean(r["tokens_in"] for r in records),
        "tokens_out_mean": _mean(r["tokens_out"] for r in records),
        "cost_per_1k_queries_usd": 1000 * (_mean(r["cost_usd"] for r in records) or 0.0),
    }
    return out


def by_category(records: list[dict]) -> dict[str, dict]:
    cats = sorted({r["category"] for r in records})
    return {c: summarize([r for r in records if r["category"] == c]) for c in cats}


def failure_taxonomy(records: list[dict]) -> dict[str, int]:
    counts = {k: 0 for k in FAILURE_ORDER}
    for r in records:
        if r["failure"]:
            counts[r["failure"]] += 1
    return {k: v for k, v in counts.items() if v}


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 0, alpha: float = 0.05
                 ) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean (cases resampled with replacement)."""
    x = np.asarray(values, float)
    if x.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(a: list[float], b: list[float], n_boot: int = 1000, seed: int = 0) -> dict:
    """Mean(a - b) with a paired percentile CI (same cases resampled for both pipelines)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    lo, hi = bootstrap_ci(list(d), n_boot, seed)
    return {"diff": float(d.mean()), "ci_low": lo, "ci_high": hi}
