"""Backtest scoring (by model, level, horizon, node, peak vs non-peak) and the release gate."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import pinball_array
from .probabilistic import qcol


def score(df: pd.DataFrame, taus: list[float] | None = None) -> dict:
    """WAPE, MASE, bias and (if quantile columns exist) scaled pinball, 80% interval coverage, P90 hit."""
    d = df[np.isfinite(df["y"].to_numpy())]
    y, f = d["y"].to_numpy(), d["yhat"].to_numpy()
    e = np.abs(y - f)
    den = y.sum()
    out = {"n": int(len(d)),
           "wape": float(e.sum() / den) if den > 0 else float("nan"),
           "mase": float(np.mean(e / d["mase_scale"].to_numpy())),
           "bias": float((f - y).sum() / den) if den > 0 else float("nan")}
    if taus and all(qcol(t) in d.columns for t in taus):
        pl = np.mean([pinball_array(y, d[qcol(t)].to_numpy(), t) for t in taus], axis=0)
        out["pinball"] = float(np.mean(pl / d["mase_scale"].to_numpy()))
        if qcol(0.1) in d.columns and qcol(0.9) in d.columns:
            lo, hi = d[qcol(0.1)].to_numpy(), d[qcol(0.9)].to_numpy()
            out["coverage_80"] = float(np.mean((y >= lo) & (y <= hi)))
        if qcol(0.9) in d.columns:
            out["p90_hit"] = float(np.mean(y <= d[qcol(0.9)].to_numpy()))
        if qcol(0.5) in d.columns:
            out["p50_hit"] = float(np.mean(y <= d[qcol(0.5)].to_numpy()))
    return out


def score_by(df: pd.DataFrame, by: list[str], taus: list[float] | None = None) -> pd.DataFrame:
    """``score`` for every group of ``by``."""
    rows = []
    for key, g in df.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key, strict=True)), **score(g, taus)})
    return pd.DataFrame(rows)


def release_gate(metrics: dict[str, dict], baseline: str, min_improvement: float) -> dict:
    """A candidate is releasable only if it beats the baseline on BOTH MASE and scaled pinball by at least
    ``min_improvement`` (relative). The champion is the releasable candidate with the lowest pinball;
    if none qualifies, the baseline is used (fallback)."""
    b = metrics[baseline]
    checks = {}
    for name, m in metrics.items():
        if name == baseline:
            continue
        checks[name] = {
            "mase": m["mase"], "pinball": m["pinball"],
            "mase_vs_baseline": m["mase"] / b["mase"] - 1,
            "pinball_vs_baseline": m["pinball"] / b["pinball"] - 1,
            "passes": bool(m["mase"] <= b["mase"] * (1 - min_improvement)
                           and m["pinball"] <= b["pinball"] * (1 - min_improvement))}
    passing = [n for n, c in checks.items() if c["passes"]]
    if passing:
        champ = min(passing, key=lambda n: metrics[n]["pinball"])
        reason = (f"{champ} beats {baseline} on MASE ({checks[champ]['mase_vs_baseline']:+.1%}) and pinball "
                  f"({checks[champ]['pinball_vs_baseline']:+.1%})")
    else:
        champ = baseline
        reason = f"no candidate beat {baseline} on both MASE and pinball by {min_improvement:.0%}: fallback"
    return {"champion": champ, "fallback": champ == baseline, "baseline": baseline,
            "baseline_metrics": {"mase": b["mase"], "pinball": b["pinball"]}, "candidates": checks,
            "min_improvement": min_improvement, "reason": reason}
