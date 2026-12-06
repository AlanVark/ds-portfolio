"""Budget-constrained offer recommendation. Output is a PROPOSAL that a person must approve.

Ranking uses calibrated churn risk times an illustrative 12-month margin value and an ASSUMED save rate:
the retail data contains no offers, so who actually responds is unknown. Each wave therefore keeps a random
holdout inside the selected group, which turns every wave into the experiment that measures uplift."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import DecisionConfig

PENDING = "PENDING_HUMAN_APPROVAL"
APPROVED = "APPROVED"


class ApprovalRequiredError(PermissionError):
    """Raised when someone tries to export offers that a person has not approved."""


def _unit_hash(keys: pd.Series, salt: str) -> np.ndarray:
    return np.array([int(hashlib.sha256(f"{salt}:{k}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                     for k in keys.astype("string")])


def recommend_offers(scored: pd.DataFrame, cfg: DecisionConfig, wave_id: str) -> pd.DataFrame:
    """Select up to `budget_offers` customers with positive illustrative expected value.

    `scored` needs customer_key, p_churn, spend_365d. Returns one row per selected customer with
    arm = 'offer' or 'holdout' (deterministic hash of key + wave) and approval_status = PENDING."""
    need = {"customer_key", "p_churn", "spend_365d"}
    if not need <= set(scored.columns):
        raise ValueError(f"scored frame needs columns {sorted(need)}")
    d = scored.copy()
    d["value_12m_illustrative"] = d["spend_365d"].clip(lower=0) * cfg.margin_rate
    d["expected_net_value_illustrative"] = (d["p_churn"] * cfg.assumed_save_rate
                                            * d["value_12m_illustrative"] - cfg.cost_per_offer)
    elig = d.loc[(d["expected_net_value_illustrative"] > 0) & (d["p_churn"] >= cfg.min_p_churn)]
    sel = elig.sort_values(["expected_net_value_illustrative", "customer_key"],
                           ascending=[False, True]).head(cfg.budget_offers).copy()
    u = _unit_hash(sel["customer_key"], f"holdout:{wave_id}")
    sel["arm"] = np.where(u < cfg.holdout_share, "holdout", "offer")
    sel["wave_id"] = wave_id
    sel["approval_status"] = PENDING
    sel["approved_by"] = ""
    sel["approved_at"] = ""
    sel["rank"] = np.arange(1, len(sel) + 1)
    return sel.reset_index(drop=True)


def approve(recs: pd.DataFrame, approver: str, note: str = "") -> pd.DataFrame:
    """Record a named person's approval of the whole wave."""
    if not approver or not approver.strip():
        raise ApprovalRequiredError("an approver name is required")
    out = recs.copy()
    out["approval_status"] = APPROVED
    out["approved_by"] = approver.strip()
    out["approved_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out["approval_note"] = note
    return out


def export_for_execution(recs: pd.DataFrame) -> pd.DataFrame:
    """Only approved 'offer' rows leave the system; holdout rows are never contacted."""
    if recs.empty:
        return recs
    if (recs["approval_status"] != APPROVED).any() or (recs["approved_by"].astype(str) == "").any():
        raise ApprovalRequiredError("offers are pending human approval; nothing exported")
    return recs.loc[recs["arm"] == "offer", ["customer_key", "wave_id", "rank"]].reset_index(drop=True)


def selection_summary(scored: pd.DataFrame, recs: pd.DataFrame,
                      group_col: str = "country_group") -> list[dict]:
    """Selection rate by group (fairness review input; country is a proxy for protected traits)."""
    if group_col not in scored.columns:
        return []
    chosen = set(recs["customer_key"])
    rows = []
    for g, sub in scored.groupby(group_col):
        rows.append({"group": str(g), "n_scored": int(len(sub)),
                     "selection_rate": float(sub["customer_key"].isin(chosen).mean()),
                     "mean_p_churn": float(sub["p_churn"].mean())})
    return rows
