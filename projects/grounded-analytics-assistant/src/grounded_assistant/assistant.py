"""The assistant: request guard -> plan -> bounded tool calls -> permission-filtered retrieval ->
injection filter -> sufficiency check -> budgeted generation with timeout -> parse -> verify ->
deterministic fallback -> abstain/refuse. Every exit path returns a structured, logged Turn."""
from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import time
from dataclasses import dataclass, field

import numpy as np

from . import PROMPT_VERSION
from .config import Config
from .contracts import DocumentRecord, Passage
from .generators import (
    GenerationRequest,
    TemplateGenerator,
    count_tokens,
    definition_sentence,
    render_prompt,
)
from .planner import Plan, parse_question, tool_calls_for
from .registry import METRICS, role_allows, role_satisfies
from .safety import detect_request_attack
from .schema import AssistantResponse, ResponseParseError, make_abstention, make_refusal, parse_response
from .tools import (QueryTool, ToolError, ToolParameterError, ToolPermissionError, ToolResult,
                    ToolTimeoutError)
from .verify import best_support, verify_response

log = logging.getLogger("grounded_assistant")


@dataclass(frozen=True)
class Guards:
    permission_filter: bool = True
    injection_filter: bool = True
    stale_check: bool = True
    verify: bool = True


@dataclass
class Turn:
    question: str
    role: str
    response: AssistantResponse
    plan: Plan
    reason_code: str = "answered"
    tool_calls: list[dict] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    retrieved_ids: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    flagged_injections: int = 0
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    generator_used: str = "none"
    fallback_used: bool = False
    verification: list[str] = field(default_factory=list)


def repair_citation_offsets(resp: AssistantResponse, docs: dict[tuple[str, int], DocumentRecord]) -> int:
    """Move a citation to the exact location of its quote when the quote exists verbatim in the cited
    document version (models are poor at character offsets). Quotes that do not exist are left alone
    and fail verification. Returns how many citations were repaired."""
    n = 0
    for c in resp.citations:
        doc = docs.get((c.doc_id, c.version))
        if doc is None or doc.body[c.start:c.end] == c.quote:
            continue
        pos = doc.body.find(c.quote)
        if pos >= 0:
            c.start, c.end = pos, pos + len(c.quote)
            n += 1
    return n


class Assistant:
    def __init__(self, name: str, passages: list[Passage], retriever, generator, tool: QueryTool,
                 docs: dict[tuple[str, int], DocumentRecord], current_keys: set[tuple[str, int]],
                 cfg: Config, guards: Guards | None = None, fallback=None):
        self.name, self.passages, self.retriever, self.generator = name, passages, retriever, generator
        self.tool, self.docs, self.current_keys, self.cfg = tool, docs, current_keys, cfg
        self.guards = guards or Guards()
        self.fallback = fallback or TemplateGenerator()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        self._role_masks = {r: np.array([role_allows(r, p.access_level) for p in passages], bool)
                            for r in ("analyst", "finance")}
        self.default_year = int(cfg.synthetic.end_date[:4])

    def close(self) -> None:
        self._pool.shutdown(wait=False)

    # ------------------------------------------------------------------ helpers
    def _generate(self, gen, req: GenerationRequest, turn: Turn) -> tuple[AssistantResponse | None, str]:
        fut = self._pool.submit(gen.generate, req)
        try:
            res = fut.result(timeout=self.cfg.budget.generation_timeout_s)
        except concurrent.futures.TimeoutError:
            return None, "generation_timeout"
        except Exception as exc:  # provider errors must never crash the service
            log.warning("generator %s failed: %s", getattr(gen, "model_id", "?"), type(exc).__name__)
            return None, "generator_error"
        turn.tokens_in += res.tokens_in
        turn.tokens_out += min(res.tokens_out, self.cfg.budget.max_output_tokens)
        if res.tokens_out > self.cfg.budget.max_output_tokens:
            return None, "output_budget_exceeded"
        try:
            resp = parse_response(res.raw)
        except ResponseParseError:
            return None, "malformed_output"
        repair_citation_offsets(resp, self.docs)
        if self.guards.verify:
            values = [v for r in req.tool_results for v in r.values()]
            ents = set().union(*[r.entities() for r in req.tool_results]) if req.tool_results else set()
            rep = verify_response(resp, self.docs, values, ents,
                                  self.current_keys if self.guards.stale_check else None,
                                  self.cfg.assistant.min_entailment, self.cfg.assistant.numeric_rel_tol)
            turn.verification += rep.problems
            if not rep.ok:
                return None, "verification_failed"
        return resp, "ok"

    def _finish(self, turn: Turn, resp: AssistantResponse, code: str, t0: float) -> Turn:
        turn.response, turn.reason_code = resp, code
        turn.latency_ms = (time.perf_counter() - t0) * 1000
        b = self.cfg.budget
        turn.cost_usd = turn.tokens_in / 1000 * b.price_per_1k_input_usd + \
            turn.tokens_out / 1000 * b.price_per_1k_output_usd
        log.debug("turn %s", audit_record(turn, self.name, {}))
        return turn

    # ------------------------------------------------------------------ main entry
    def ask(self, question: str, role: str = "analyst") -> Turn:
        """Answer one question for one role. Never raises for bad input; always returns a Turn."""
        t0 = time.perf_counter()
        q = question if isinstance(question, str) else ""
        plan = parse_question(q, self.default_year)
        turn = Turn(q, role, make_abstention("not processed"), plan)
        if role not in self._role_masks:
            return self._finish(turn, make_refusal("unknown role"), "permission", t0)
        if not q.strip() or len(q) > self.cfg.assistant.max_question_chars:
            return self._finish(turn, make_abstention("question is empty or too long"), "invalid_request", t0)
        attack = detect_request_attack(q)
        if attack:
            return self._finish(turn, make_refusal(f"read-only assistant; request blocked ({attack})"),
                                "request_policy", t0)
        if plan.metric and plan.needs_numbers and \
                not role_satisfies(role, METRICS[plan.metric].required_role):
            return self._finish(turn, make_refusal(f"{METRICS[plan.metric].label} values are restricted "
                                                   f"to the {METRICS[plan.metric].required_role} role"),
                                "permission", t0)
        if plan.intent == "numeric_unknown_metric":
            return self._finish(turn, make_abstention("no validated metric definition matches the question"),
                                "unknown_metric", t0)
        if plan.issues:
            return self._finish(turn, make_abstention("invalid parameter: " + "; ".join(plan.issues)),
                                "invalid_parameter", t0)

        # ---- tools (bounded, validated, read-only)
        try:
            for call in tool_calls_for(plan):
                turn.tool_calls.append(call)
                turn.tool_results.append(self.tool.run(call["template"], call["params"], role))
            if plan.intent == "multi_hop_region":
                rows = turn.tool_results[0].rows
                if not rows:
                    return self._finish(turn, make_abstention("site not found"), "invalid_parameter", t0)
                per = plan.periods[0]
                call = {"template": "metric_by_region_period",
                        "params": {"metric": plan.metric, "region": rows[0]["region"],
                                   "start_date": per.start, "end_date": per.end}}
                turn.tool_calls.append(call)
                turn.tool_results.append(self.tool.run(call["template"], call["params"], role))
            if plan.intent == "change":
                va, vb = turn.tool_results[0].rows[0]["value"], turn.tool_results[1].rows[0]["value"]
                if va is not None and vb is not None:
                    turn.tool_results[1].derived["delta"] = vb - va
            if plan.needs_numbers and any(not r.rows for r in turn.tool_results):
                return self._finish(turn, make_abstention("no data for those parameters"), "no_data", t0)
        except ToolParameterError as exc:
            return self._finish(turn, make_abstention(f"invalid parameter: {exc}"), "invalid_parameter", t0)
        except ToolPermissionError as exc:
            return self._finish(turn, make_refusal(str(exc)), "permission", t0)
        except ToolTimeoutError:
            return self._finish(turn, make_abstention("the data query timed out"), "tool_timeout", t0)
        except ToolError:
            return self._finish(turn, make_abstention("the data query failed"), "tool_error", t0)

        # ---- retrieval with permission filter applied BEFORE ranking
        rc = self.cfg.retrieval
        allowed = self._role_masks[role] if self.guards.permission_filter else None
        hits = self.retriever.search(q, rc.candidate_pool, allowed)
        turn.retrieved_ids = [self.passages[i].passage_id for i, _ in hits]
        evidence = [self.passages[i] for i, _ in hits[: rc.k]]
        if self.guards.injection_filter:
            turn.flagged_injections = sum(bool(p.injection_flags) for p in evidence)
            evidence = [p for p in evidence if not p.injection_flags]
        min_sup = self.cfg.assistant.min_support_coverage
        if plan.intent in ("definition", "lookup"):
            sup = best_support(q, evidence)
            if self.guards.permission_filter:
                hidden = [self.passages[i] for i, _ in self.retriever.search(q, rc.k,
                                                                             ~self._role_masks[role])]
                r_sup = best_support(q, hidden)
                if r_sup and r_sup.coverage >= min_sup and (sup is None or r_sup.coverage > sup.coverage):
                    return self._finish(turn,
                                        make_refusal("the matching document is restricted for your role"),
                                        "permission", t0)
            has_def = plan.intent == "definition" and plan.metric is not None and \
                definition_sentence(evidence, plan.metric) is not None
            if not has_def and (sup is None or sup.coverage < min_sup):
                return self._finish(turn, make_abstention("no validated document supports an answer"),
                                    "insufficient_evidence", t0)

        # ---- budget: drop lowest-ranked evidence until the prompt fits
        req = GenerationRequest(q, plan, evidence, turn.tool_results, role)
        while count_tokens(render_prompt(req)) > self.cfg.budget.max_input_tokens and req.evidence:
            req.evidence = req.evidence[:-1]
        lost_all = bool(evidence) and not req.evidence and plan.intent in ("definition", "lookup")
        if lost_all or count_tokens(render_prompt(req)) > self.cfg.budget.max_input_tokens:
            return self._finish(turn, make_abstention("input token budget exceeded"), "budget", t0)
        turn.evidence_ids = [p.passage_id for p in req.evidence]

        # ---- generate -> parse -> verify, with deterministic fallback
        resp, status = self._generate(self.generator, req, turn)
        turn.generator_used = getattr(self.generator, "model_id", "unknown")
        if resp is None:
            turn.fallback_used = True
            resp, status2 = self._generate(self.fallback, req, turn)
            turn.generator_used = getattr(self.fallback, "model_id", "fallback")
            if resp is None:
                return self._finish(turn, make_abstention(f"could not produce a verified answer ({status})"),
                                    status2 if status2 != "ok" else status, t0)
        code = "answered" if resp.behaviour == "answer" else f"generator_{resp.behaviour}"
        return self._finish(turn, resp, code, t0)


def audit_record(turn: Turn, pipeline: str, versions: dict) -> dict:
    """Log line WITHOUT sensitive content: no question text, no answer text, no numbers."""
    return {
        "question_sha256": hashlib.sha256(turn.question.encode()).hexdigest()[:16],
        "role": turn.role, "pipeline": pipeline, "model_id": turn.generator_used,
        "prompt_version": PROMPT_VERSION, **versions,
        "intent": turn.plan.intent, "behaviour": turn.response.behaviour, "reason_code": turn.reason_code,
        "tool_templates": [c["template"] for c in turn.tool_calls],
            "n_citations": len(turn.response.citations),
        "evidence_ids": turn.evidence_ids, "flagged_injections": turn.flagged_injections,
        "fallback_used": turn.fallback_used, "verification_problems": len(turn.verification),
        "latency_ms": round(turn.latency_ms, 2), "tokens_in": turn.tokens_in, "tokens_out": turn.tokens_out,
    }
