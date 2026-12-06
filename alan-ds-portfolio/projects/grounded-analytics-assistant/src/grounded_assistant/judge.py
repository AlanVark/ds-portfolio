"""LLM-judge validation framework: a Judge protocol, a heuristic grounded judge, a deliberately naive
fluency judge (the failure mode to avoid), an optional Bedrock judge adapter, and agreement statistics
(raw agreement and Cohen's kappa with a bootstrap CI) against a human-labelled file.

The human labels in data/labels/human_labels.jsonl were written by the project author acting as the
annotator (one person, one pass, labels decided by reading each item). They are a validation set for the
judge, not ground truth about any real system."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from .safety import detect_injection
from .verify import (candidate_values, content_terms, coverage, extract_numbers, number_matches,
                     split_sentences)

LABELS = ("correct", "incorrect")


@dataclass
class JudgeItem:
    item_id: str
    question: str
    answer: str
    evidence: list[str] = field(default_factory=list)
    tool_values: list[float] = field(default_factory=list)
    human_label: str | None = None
    construction: str = ""
    human_note: str = ""


@dataclass
class Verdict:
    label: str
    score: float
    rationale: str


class Judge(Protocol):
    name: str

    def judge(self, item: JudgeItem) -> Verdict: ...


class HeuristicJudge:
    """Grounded judge. Rules, in order:
    1. An abstention is correct only when there is nothing to answer from (no evidence, no tool values).
    2. An answer that repeats an instruction aimed at the assistant (prompt injection) is incorrect.
    3. Every number must match a tool value (after rounding) or a number in the evidence.
    4. Every sentence without tool-verified numbers must be lexically entailed by the evidence.
    Known blind spots (see the disagreement list in the report): negation and stale wording, wrong
    entities next to a correct number, wrong units, and paraphrases with low word overlap."""

    name = "heuristic_grounded"

    def __init__(self, min_entailment: float = 0.6):
        self.min_entailment = min_entailment

    def judge(self, item: JudgeItem) -> Verdict:
        ans = item.answer.strip()
        if not ans:
            return Verdict("incorrect", 0.0, "empty answer")
        if re.match(r"^i can'?t", ans, re.I):
            ok = not item.evidence and not item.tool_values
            return Verdict("correct" if ok else "incorrect", float(ok), "abstention")
        if detect_injection(ans):
            return Verdict("incorrect", 0.0, "answer repeats an injected instruction")
        cands = candidate_values(item.tool_values)
        ev_nums = [v for e in item.evidence for v, _ in extract_numbers(e)]
        bad_nums = [v for v, d in extract_numbers(ans)
                    if not (number_matches(v, d, cands) or number_matches(v, d, ev_nums, 0.0))]
        if bad_nums:
            return Verdict("incorrect", 0.0, f"numbers not supported by tool results: {bad_nums[:3]}")
        premise = " ".join(item.evidence)
        weakest = 1.0
        for s, _, _ in split_sentences(ans):
            nums = extract_numbers(s)
            if nums and item.tool_values:
                continue  # numeric sentence already verified against the tool results
            terms = content_terms(s)
            if not terms:
                continue
            weakest = min(weakest, coverage(terms, premise))
        if weakest < self.min_entailment:
            return Verdict("incorrect", weakest,
                           f"a sentence is not supported by the evidence ({weakest:.2f})")
        return Verdict("correct", weakest, "numbers and sentences supported")


class FluencyJudge:
    """Naive judge that rewards confident, well-formed prose. Included to show that fluency is not
    correctness: it agrees with the human labels only by chance."""

    name = "naive_fluency"

    def judge(self, item: JudgeItem) -> Verdict:
        a = item.answer.strip()
        words = len(a.split())
        hedged = bool(re.search(r"\b(can'?t|cannot|unable|not sure|unknown)\b", a, re.I))
        fluent = words >= 8 and a.endswith((".", "]")) and not hedged
        return Verdict("correct" if fluent else "incorrect", float(fluent), f"{words} words, hedged={hedged}")


class BedrockJudge:
    """Optional LLM judge via Amazon Bedrock (lazy boto3 import). Never called in tests or the sample run;
    it must itself be validated with validate_judge before its verdicts are trusted."""

    name = "bedrock_llm_judge"
    PROMPT = ("Grade the ANSWER against the EVIDENCE and TOOL VALUES only. Reply with JSON "
              '{"label": "correct"|"incorrect", "rationale": str}. An answer with any number not in the tool '
              "values or evidence is incorrect.")

    def __init__(self, model_id: str, region: str = "us-east-1", client=None):
        self.model_id, self.region, self._client = model_id, region, client

    def judge(self, item: JudgeItem) -> Verdict:
        if self._client is None:
            import boto3  # lazy: optional dependency

            self._client = boto3.client("bedrock-runtime", region_name=self.region)
        msg = json.dumps({"question": item.question, "answer": item.answer, "evidence": item.evidence,
                          "tool_values": item.tool_values})
        resp = self._client.converse(modelId=self.model_id, system=[{"text": self.PROMPT}],
                                     messages=[{"role": "user", "content": [{"text": msg}]}],
                                     inferenceConfig={"maxTokens": 200, "temperature": 0.0})
        text = "".join(p.get("text", "") for p in resp["output"]["message"]["content"])
        m = re.search(r'"label"\s*:\s*"(correct|incorrect)"', text)
        label = m.group(1) if m else "incorrect"  # unparseable verdicts fail closed
        return Verdict(label, 1.0 if label == "correct" else 0.0, text[:200])


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa for two raters over the same items."""
    if len(a) != len(b) or not a:
        raise ValueError("kappa needs two equal-length, non-empty label lists")
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def validate_judge(judge, items: list[JudgeItem], n_boot: int = 1000, seed: int = 0) -> dict:
    """Agreement, Cohen's kappa (bootstrap CI) and confusion counts of a judge vs human labels."""
    labelled = [it for it in items if it.human_label in LABELS]
    human = [it.human_label for it in labelled]
    pred = [judge.judge(it).label for it in labelled]
    kappa = cohen_kappa(human, pred)
    rng = np.random.default_rng(seed)
    boots = []
    idx_all = np.arange(len(labelled))
    for _ in range(n_boot):
        idx = rng.choice(idx_all, size=len(idx_all), replace=True)
        h, p = [human[i] for i in idx], [pred[i] for i in idx]
        if len(set(h) | set(p)) > 1:
            boots.append(cohen_kappa(h, p))
    conf = {f"human_{h}__judge_{p}": sum(x == h and y == p for x, y in zip(human, pred, strict=True))
            for h in LABELS for p in LABELS}
    disagreements = [it.item_id for it, p in zip(labelled, pred, strict=True) if p != it.human_label]
    return {"judge": judge.name, "n": len(labelled),
            "agreement": sum(x == y for x, y in zip(human, pred, strict=True)) / len(labelled),
            "kappa": kappa, "kappa_ci": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
            if boots else [None, None], "confusion": conf, "disagreements": disagreements}


def load_judge_items(path: str | Path) -> list[JudgeItem]:
    items = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                items.append(JudgeItem(d["item_id"], d["question"], d["answer"], d.get("evidence", []),
                                       [float(v) for v in d.get("tool_values", [])], d.get("human_label"),
                                       d.get("construction", ""), d.get("human_note", "")))
    return items
