"""Production path: model registry + rollback, scoring with inference ids, alert dedup, inspection queue,
delayed-label reconciliation. Runs in shadow mode: inspections are logged, devices are not changed."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .calibration import IsotonicCalibrator
from .config import AI4IConfig
from .features import ai4i_features
from .models import LogisticIRLS, RuleBaseline, gbm_from_dict, sigmoid

INFERENCE_NAMESPACE = uuid.UUID("6f1c2a52-6d8e-4c38-9a77-0d7f1d1c0a04")


class ScoringModel:
    """A deployable bundle: base model + calibrator + threshold + feature list + version."""

    def __init__(self, payload: dict):
        self.payload = payload
        self.version = payload["version"]
        self.features = payload["features"]
        self.threshold = float(payload["threshold"])
        base = payload["base"]
        if base["kind"] == "hist_gbm":
            self._raw = gbm_from_dict(base).predict_proba
        elif base["kind"] == "logistic":
            lr = LogisticIRLS(base["l2"])
            lr.coef_, lr.mu_, lr.sd_ = (np.asarray(base[k], float) for k in ("coef", "mu", "sd"))
            self._raw = lr.predict_proba
        elif base["kind"] == "rule":
            rb = RuleBaseline(base["wear_limit"], tuple(base["power_band"]), self.features)
            self._raw = lambda X: np.clip(rb.score(X) / 2.3, 0, 1)
        else:
            raise ValueError(f"unknown base model kind {base['kind']}")
        cal = payload.get("calibrator")
        self._cal = None
        if cal and cal["kind"] == "isotonic":
            iso = IsotonicCalibrator()
            iso.x_, iso.y_ = np.asarray(cal["x"], float), np.asarray(cal["y"], float)
            self._cal = iso.transform
        elif cal and cal["kind"] == "platt":
            self._cal = lambda p: sigmoid(cal["b"] + cal["a"] * np.log(np.clip(p, 1e-9, 1 - 1e-9)
                                                                       / np.clip(1 - p, 1e-9, 1)))

    def predict(self, X) -> np.ndarray:
        p = self._raw(np.asarray(X, float))
        return self._cal(p) if self._cal is not None else p


def build_payload(version: str, base: dict, calibrator: dict | None, threshold: float,
                  features: list[str], metrics: dict) -> dict:
    return {"version": version, "base": base, "calibrator": calibrator, "threshold": float(threshold),
            "features": list(features), "metrics": metrics}


class ModelRegistry:
    """File-based registry: immutable models/<version>.json, ACTIVE pointer, append-only history."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        (self.root / "models").mkdir(parents=True, exist_ok=True)

    def register(self, payload: dict) -> Path:
        p = self.root / "models" / f"{payload['version']}.json"
        if p.exists():
            raise FileExistsError(f"model version {payload['version']} already registered (immutable)")
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    def versions(self) -> list[str]:
        return sorted(x.stem for x in (self.root / "models").glob("*.json"))

    def _history(self) -> list[dict]:
        h = self.root / "history.jsonl"
        if not h.exists():
            return []
        return [json.loads(line) for line in h.read_text(encoding="utf-8").splitlines() if line.strip()]

    def activate(self, version: str, reason: str = "", rolled_back_from: str | None = None) -> None:
        if version not in self.versions():
            raise KeyError(f"unknown model version {version}")
        (self.root / "ACTIVE").write_text(version, encoding="utf-8")
        rec = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "active": version,
               "reason": reason, "rolled_back_from": rolled_back_from}
        with open(self.root / "history.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    def active(self) -> str | None:
        a = self.root / "ACTIVE"
        return a.read_text(encoding="utf-8").strip() if a.exists() else None

    def rollback(self, reason: str) -> str:
        """Re-activate the most recent earlier version that has not itself been rolled back.

        The version being rolled back is marked in history, so repeated rollbacks walk further back
        instead of bouncing to a known-bad release.
        """
        hist = self._history()
        cur = self.active()
        blocked = {h.get("rolled_back_from") for h in hist} | {cur}
        prev = [h["active"] for h in hist if h["active"] not in blocked]
        if not prev:
            raise RuntimeError("no earlier version to roll back to")
        self.activate(prev[-1], reason=f"rollback: {reason}", rolled_back_from=cur)
        return prev[-1]

    def load(self, version: str | None = None) -> ScoringModel:
        v = version or self.active()
        if v is None:
            raise RuntimeError("no active model")
        return ScoringModel(json.loads((self.root / "models" / f"{v}.json").read_text(encoding="utf-8")))


def inference_id(model_version: str, device_id: str, ts: int) -> str:
    """Deterministic id (uuid5) so re-scoring the same reading with the same model is idempotent."""
    return str(uuid.uuid5(INFERENCE_NAMESPACE, f"{model_version}|{device_id}|{int(ts)}"))


def stream_features(agg: pd.DataFrame, cfg: AI4IConfig) -> pd.DataFrame:
    """AI4I model features from windowed stream rows (point-in-time values at event time ts)."""
    base = pd.DataFrame({
        "air_temp_c": agg["air_temp_k"] - 273.15, "process_temp_c": agg["process_temp_k"] - 273.15,
        "rpm": agg["rpm"], "torque_nm": agg["torque_nm"], "tool_wear_min": agg["tool_wear_min"],
        "type": agg["type"]})
    return ai4i_features(base, cfg)


def score_stream(agg: pd.DataFrame, model: ScoringModel, cfg: AI4IConfig) -> pd.DataFrame:
    """Score every aggregated reading; returns the inference log (one row per inference_id)."""
    X = stream_features(agg, cfg)
    p = model.predict(X[model.features].to_numpy())
    log = agg[["device_id", "episode", "ts"]].copy()
    log["model_version"] = model.version
    log["p"] = p
    log["alert_raw"] = p >= model.threshold
    log["inference_id"] = [inference_id(model.version, d, t) for d, t in zip(log["device_id"], log["ts"],
                                                                             strict=True)]
    if log["inference_id"].duplicated().any():
        raise ValueError("duplicate inference ids: the same reading was scored twice")
    return log


def dedup_alerts(scores: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """One alert per (device, episode): the first time the score crosses the threshold."""
    raw = scores[scores["alert_raw"]].sort_values(["ts", "p"], ascending=[True, False], kind="stable")
    first = raw.drop_duplicates(["device_id", "episode"], keep="first")
    return first.reset_index(drop=True), int(len(raw) - len(first))


def inspection_queue(alerts: pd.DataFrame, failures: pd.DataFrame, budget_per_step: int,
                     n_steps: int, alert_horizon: int) -> pd.DataFrame:
    """Mock queue: each step inspect at most `budget_per_step` open alerts, highest risk first.

    An alert leaves the queue when inspected, or expires when its device fails while still queued.
    An inspection is useful if the device's episode fails within `alert_horizon` steps (shadow mode:
    the inspection is logged, the simulated device is not changed, so labels stay unbiased).
    """
    fail_ts = {(d, int(e)): int(t) for d, e, t in failures[["device_id", "episode", "ts"]].itertuples(
        index=False)}
    pending: list[dict] = []
    done = []
    by_ts = {t: g for t, g in alerts.groupby("ts")}
    for t in range(n_steps):
        if t in by_ts:
            pending += by_ts[t].to_dict("records")
        still = []
        for a in pending:
            ft = fail_ts.get((a["device_id"], int(a["episode"])))
            if ft is not None and ft < t:
                done.append({**a, "inspected_at": None, "lead_steps": None,
                             "outcome": "expired_failed_in_queue"})
            else:
                still.append(a)
        still.sort(key=lambda a: -a["p"])
        for a in still[:budget_per_step]:
            ft = fail_ts.get((a["device_id"], int(a["episode"])))
            useful = ft is not None and ft - t <= alert_horizon
            done.append({**a, "inspected_at": t, "lead_steps": None if ft is None else ft - t,
                         "outcome": ("inspected_before_failure" if useful
                                     else "inspected_no_failure_in_horizon")})
        pending = still[budget_per_step:]
    for a in pending:
        done.append({**a, "inspected_at": None, "lead_steps": None, "outcome": "still_queued"})
    return pd.DataFrame(done)


def reconcile_labels(scores: pd.DataFrame, failures: pd.DataFrame, now: int, label_window: int,
                     label_delay: int) -> dict:
    """Join delayed labels: label = 1 if the episode fails within [ts, ts + label_window].

    A score is resolved only once its maintenance record can exist: ts + label_delay <= now. Later
    scores stay pending (they are not counted as negatives). Failures of later episodes (after a repair)
    are never attributed to an earlier episode.
    """
    f = failures.rename(columns={"ts": "fail_ts"})[["device_id", "episode", "fail_ts"]]
    s = scores.merge(f, on=["device_id", "episode"], how="left")
    resolved = (s["ts"] + max(label_delay, label_window)) <= now
    lead = s["fail_ts"] - s["ts"]
    s["label"] = np.where(s["fail_ts"].notna() & (lead >= 0) & (lead <= label_window), 1, 0)
    return {"resolved": s[resolved].reset_index(drop=True), "pending": int((~resolved).sum()),
            "n_resolved": int(resolved.sum())}
