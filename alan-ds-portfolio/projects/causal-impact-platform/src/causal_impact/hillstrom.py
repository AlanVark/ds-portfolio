"""Real-data validation on the randomized Hillstrom (MineThatData, 2008) e-mail experiment.

LaLonde-style check: does an observational method recover the experimental answer?

1. RCT benchmark: 64,000 customers were randomized to Mens / Womens / No e-mail. The difference in means
   of "any e-mail" vs "no e-mail" is an unbiased ATE for visit, conversion and spend.
2. Deliberate confounding: with a fixed seed, keep each e-mailed customer with probability
   p1(X) = sigmoid(s(X)) and each control with p0(X) = sigmoid(-s(X)), where
   s(X) = k * (0.8 z(log1p history) - 0.8 z(recency) - 0.5 newbie_c + 0.5 multichannel_c).
   Engaged customers are kept as treated, lapsed ones as controls, so the naive comparison is biased up.
   Because P(D=1 | X, kept) has logit log(pi / (1 - pi)) + s(X), which is linear in the features, the
   logistic propensity model is correctly specified by construction (the outcome model is not).
3. Benchmark for the observational estimand (ATT of retained e-mailed customers): the experimental
   difference in means on the FULL randomized data weighted by the known retention probability p1(X).
   Bias = observational estimate - benchmark. Intervals come from one bootstrap that resamples customers
   from the full data, so the benchmark and the estimates share their sampling noise.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import HillstromConfig
from .contracts import DataContractError
from .crosssection import att_core, balance_table, ols_cluster, overlap_summary, sigmoid

HILLSTROM_COLUMNS = ("recency", "history_segment", "history", "mens", "womens", "zip_code", "newbie",
                     "channel", "segment", "visit", "conversion", "spend")
HILLSTROM_SEGMENTS = ("Mens E-Mail", "Womens E-Mail", "No E-Mail")
HILLSTROM_ZIPS = ("Urban", "Suburban", "Rural")
HILLSTROM_CHANNELS = ("Phone", "Web", "Multichannel")
_HS_BINARY = ("mens", "womens", "newbie", "visit", "conversion")


def read_hillstrom(path: str | Path) -> pd.DataFrame:
    """Read the Hillstrom CSV (the original file or the committed synthetic fixture)."""
    p = Path(path)
    if not p.exists():
        raise DataContractError(f"Hillstrom file not found: {p} (run scripts/download_data.py)")
    return pd.read_csv(p)


def clean_hillstrom(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Drop invalid customer rows, one counted rule at a time. Returns (clean_df, cleaning_log)."""
    missing = [c for c in HILLSTROM_COLUMNS if c not in df.columns]
    if missing:
        raise DataContractError(f"Hillstrom data missing required columns: {missing}")
    if df.empty:
        raise DataContractError("Hillstrom data is empty")
    cur = df.reset_index(drop=True)
    log: list[dict] = []

    def _drop(rule: str, mask: pd.Series, description: str) -> None:
        nonlocal cur
        n = int(mask.sum())
        log.append({"rule": rule, "rows_before": int(len(cur)), "rows_dropped": n,
                    "description": description})
        if n:
            cur = cur.loc[~mask.to_numpy()].reset_index(drop=True)

    req = [c for c in HILLSTROM_COLUMNS if c != "history_segment"]
    _drop("missing_values", cur[req].isna().any(axis=1), "null in a required column")
    # The published file spells one zip value "Surburban"; this is a label fix, not a bad record.
    typo = cur["zip_code"] == "Surburban"
    log.append({"rule": "zip_code_spelling", "rows_before": int(len(cur)), "rows_dropped": 0,
                "rows_fixed": int(typo.sum()), "description": "'Surburban' relabelled 'Suburban' (kept)"})
    if typo.any():
        cur["zip_code"] = cur["zip_code"].where(~typo, "Suburban")
    bad_cat = (~cur["segment"].isin(HILLSTROM_SEGMENTS) | ~cur["zip_code"].isin(HILLSTROM_ZIPS)
               | ~cur["channel"].isin(HILLSTROM_CHANNELS))
    _drop("invalid_category", bad_cat, "segment, zip_code or channel outside the documented values")
    bad_bin = np.zeros(len(cur), bool)
    for c in _HS_BINARY:
        bad_bin |= ~cur[c].isin([0, 1]).to_numpy()
    _drop("invalid_binary", pd.Series(bad_bin), "a 0/1 field holds another value")
    rec = pd.to_numeric(cur["recency"], errors="coerce")
    _drop("recency_out_of_range", rec.isna() | (rec % 1 != 0) | (rec < 1) | (rec > 12),
          "recency must be an integer month in [1, 12]")
    _drop("negative_amount", (cur["history"] < 0) | (cur["spend"] < 0), "negative history or spend")
    _drop("spend_without_conversion", (cur["spend"] > 0) & (cur["conversion"] == 0),
          "spend > 0 recorded for a non-converting customer")
    return cur, log


def validate_hillstrom(df: pd.DataFrame, min_per_arm: int = 30) -> dict:
    """Post-cleaning contract: every arm present with enough customers."""
    counts = df["segment"].value_counts()
    short = [s for s in HILLSTROM_SEGMENTS if counts.get(s, 0) < min_per_arm]
    if short:
        raise DataContractError(f"Hillstrom arms with fewer than {min_per_arm} customers: {short}")
    return {"n_rows": int(len(df)), "arm_counts": {s: int(counts[s]) for s in HILLSTROM_SEGMENTS}}


def simulate_hillstrom(n: int = 3000, seed: int = 0, visit_lift: float = 0.5,
                       conversion_lift: float = 0.6) -> pd.DataFrame:
    """Synthetic data with the Hillstrom schema and randomized assignment (for tests and fixtures).

    Lifts are on the logit scale and grow with purchase history, so effects are heterogeneous and
    selection on history changes the ATT, as in the real data.
    """
    rng = np.random.default_rng(seed)
    recency = rng.integers(1, 13, n)
    history = np.round(rng.lognormal(np.log(150), 0.9, n) + 29.99, 2)
    mens = rng.binomial(1, 0.55, n)
    womens = np.where(mens == 1, rng.binomial(1, 0.45, n), 1)
    zip_code = rng.choice(HILLSTROM_ZIPS, n, p=[0.4, 0.45, 0.15])
    newbie = rng.binomial(1, 0.5, n)
    channel = rng.choice(HILLSTROM_CHANNELS, n, p=[0.44, 0.44, 0.12])
    segment = rng.choice(HILLSTROM_SEGMENTS, n)
    treat = (segment != "No E-Mail").astype(float)
    zh = (np.log1p(history) - np.log1p(history).mean()) / np.log1p(history).std()
    base = -2.0 + 0.5 * zh - 0.06 * (recency - 6) - 0.2 * newbie + 0.3 * (channel == "Multichannel")
    visit = rng.binomial(1, sigmoid(base + treat * visit_lift * (1 + 0.3 * zh)))
    conv = visit * rng.binomial(1, sigmoid(-2.6 + 0.3 * zh + treat * conversion_lift))
    spend = np.where(conv == 1, np.round(rng.lognormal(np.log(90), 0.6, n), 2), 0.0)
    bands = pd.cut(history, [0, 100, 200, 350, 500, 750, 1000, np.inf],
                   labels=["1) $0 - $100", "2) $100 - $200", "3) $200 - $350", "4) $350 - $500",
                           "5) $500 - $750", "6) $750 - $1,000", "7) $1,000 +"])
    return pd.DataFrame({"recency": recency, "history_segment": bands.astype(str), "history": history,
                         "mens": mens, "womens": womens, "zip_code": zip_code, "newbie": newbie,
                         "channel": channel, "segment": segment, "visit": visit, "conversion": conv,
                         "spend": spend})


def hillstrom_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Pre-treatment covariates only (standardised). Outcomes and assignment are never features."""
    cols = {
        "recency": df["recency"].to_numpy(float),
        "log1p_history": np.log1p(df["history"].to_numpy(float)),
        "newbie": df["newbie"].to_numpy(float),
        "mens": df["mens"].to_numpy(float),
        "womens": df["womens"].to_numpy(float),
        "zip_urban": (df["zip_code"] == "Urban").to_numpy(float),
        "zip_suburban": (df["zip_code"] == "Suburban").to_numpy(float),
        "channel_phone": (df["channel"] == "Phone").to_numpy(float),
        "channel_web": (df["channel"] == "Web").to_numpy(float),
    }
    X = np.column_stack(list(cols.values()))
    sd = X.std(0)
    return (X - X.mean(0)) / np.where(sd > 0, sd, 1.0), list(cols)


def selection_probabilities(df: pd.DataFrame, strength: float) -> tuple[np.ndarray, np.ndarray]:
    """Retention probabilities (p1 for e-mailed, p0 for controls) that induce confounding."""
    def z(v: np.ndarray) -> np.ndarray:
        return (v - v.mean()) / v.std() if v.std() > 0 else v * 0

    lh = np.log1p(df["history"].to_numpy(float))
    rec = df["recency"].to_numpy(float)
    nb = df["newbie"].to_numpy(float)
    mc = (df["channel"] == "Multichannel").to_numpy(float)
    s = strength * (0.8 * z(lh) - 0.8 * z(rec) - 0.5 * (nb - nb.mean()) + 0.5 * (mc - mc.mean()))
    return sigmoid(s), sigmoid(-s)


def _hs_weighted_diff(Y: np.ndarray, d: np.ndarray, w: np.ndarray) -> np.ndarray:
    wt, wc = w * d, w * (1 - d)
    return (wt @ Y) / wt.sum() - (wc @ Y) / wc.sum()


def rct_benchmark(df: pd.DataFrame, outcomes: list[str]) -> dict:
    """Any e-mail vs no e-mail difference in means with Welch 95% intervals."""
    d = (df["segment"] != "No E-Mail").to_numpy()
    out = {}
    for o in outcomes:
        y = df[o].to_numpy(float)
        a, b = y[d], y[~d]
        est = float(a.mean() - b.mean())
        se = float(np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size))
        out[o] = {"estimate": est, "se": se, "ci_low": est - 1.96 * se, "ci_high": est + 1.96 * se,
                  "mean_treated": float(a.mean()), "mean_control": float(b.mean()),
                  "n_treated": int(a.size), "n_control": int(b.size)}
    return out


def _hs_ci(draws: np.ndarray, alpha: float) -> tuple[float, float]:
    lo, hi = np.quantile(draws[np.isfinite(draws)], [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def hillstrom_validation(df_raw: pd.DataFrame, hc: HillstromConfig, alpha: float = 0.05,
                         n_boot: int | None = None) -> dict:
    """Run the full LaLonde-style check. Returns a JSON-ready dict."""
    df, clog = clean_hillstrom(df_raw)
    contract = validate_hillstrom(df)
    outcomes = list(hc.outcomes)
    d = (df["segment"] != "No E-Mail").to_numpy(float)
    Y = df[outcomes].to_numpy(float)
    X, names = hillstrom_features(df)
    p1, p0 = selection_probabilities(df, hc.selection_strength)
    rng = np.random.default_rng(hc.selection_seed)
    kept = rng.random(len(df)) < np.where(d == 1, p1, p0)

    rct = rct_benchmark(df, outcomes)
    bench = _hs_weighted_diff(Y, d, p1)
    obs = att_core(X[kept], Y[kept], d[kept], hc.trim)
    methods = ("naive", "regression", "ipw", "aipw")

    xk, dk = X[kept], d[kept]
    centre = xk[dk == 1].mean(0)
    xc = xk - centre
    Z = np.column_stack([np.ones(dk.size), dk, xc, dk[:, None] * xc])
    hc1 = [float(ols_cluster(Z, Y[kept][:, j], np.arange(dk.size))["se"][1]) for j in range(len(outcomes))]

    B = n_boot or hc.n_boot
    brng = np.random.default_rng(hc.selection_seed + 1)
    n = len(df)
    bench_b = np.empty((B, len(outcomes)))
    rct_b = np.empty((B, len(outcomes)))
    est_b = {m: np.empty((B, len(outcomes))) for m in methods}
    ones = np.ones(n)
    for b in range(B):
        ii = brng.integers(0, n, n)
        Yi, di = Y[ii], d[ii]
        bench_b[b] = _hs_weighted_diff(Yi, di, p1[ii])
        rct_b[b] = _hs_weighted_diff(Yi, di, ones)
        kk = kept[ii]
        r = att_core(X[ii][kk], Yi[kk], di[kk], hc.trim)
        for m in methods:
            est_b[m][b] = r[m]

    results = {}
    for j, o in enumerate(outcomes):
        bl, bh = _hs_ci(bench_b[:, j], alpha)
        row = {"rct_ate": rct[o],
               "benchmark_att": {"estimate": float(bench[j]), "ci_low": bl, "ci_high": bh,
                                 "note": "experimental ATT for the retained e-mailed population"},
               "estimators": {}}
        for m in methods:
            est = float(obs[m][j])
            lo, hi = _hs_ci(est_b[m][:, j], alpha)
            bias_draws = est_b[m][:, j] - bench_b[:, j]
            blo, bhi = _hs_ci(bias_draws, alpha)
            entry = {"estimate": est, "ci_low": lo, "ci_high": hi, "bias": est - float(bench[j]),
                     "bias_ci_low": blo, "bias_ci_high": bhi,
                     "bias_ci_covers_zero": bool(blo <= 0 <= bhi)}
            if m == "regression":
                entry["hc1_se"] = hc1[j]
            row["estimators"][m] = entry
        nb = abs(row["estimators"]["naive"]["bias"])
        ab = abs(row["estimators"]["aipw"]["bias"])
        row["aipw_bias_reduction"] = float(1 - ab / nb) if nb > 0 else None
        results[o] = row

    e, keep = obs["e"], obs["keep"]
    return {
        "dataset": "Hillstrom MineThatData e-mail experiment (2008), any e-mail vs no e-mail",
        "cleaning_log": clog, "contract": contract,
        "selection": {"strength": hc.selection_strength, "seed": hc.selection_seed,
                      "n_full": int(n), "n_kept": int(kept.sum()),
                      "n_kept_treated": int((kept & (d == 1)).sum()),
                      "n_kept_control": int((kept & (d == 0)).sum())},
        "outcomes": results, "n_boot": B, "alpha": alpha,
        "overlap": overlap_summary(e, dk, keep, hc.trim),
        "balance": balance_table(xk, names, dk, e, keep),
        "features": names,
    }


def hillstrom_rows(hs: dict) -> list[dict]:
    """Flatten the Hillstrom validation into one row per (outcome, estimator)."""
    rows = []
    for outcome, r in hs["outcomes"].items():
        b = r["benchmark_att"]
        rows.append({"outcome": outcome, "estimator": "rct_ate_full_sample",
                     "estimate": r["rct_ate"]["estimate"], "ci_low": r["rct_ate"]["ci_low"],
                     "ci_high": r["rct_ate"]["ci_high"], "bias": None, "bias_ci_low": None,
                     "bias_ci_high": None})
        rows.append({"outcome": outcome, "estimator": "benchmark_att_experimental",
                     "estimate": b["estimate"], "ci_low": b["ci_low"], "ci_high": b["ci_high"],
                     "bias": 0.0, "bias_ci_low": None, "bias_ci_high": None})
        for m, e in r["estimators"].items():
            rows.append({"outcome": outcome, "estimator": m, "estimate": e["estimate"],
                         "ci_low": e["ci_low"], "ci_high": e["ci_high"], "bias": e["bias"],
                         "bias_ci_low": e["bias_ci_low"], "bias_ci_high": e["bias_ci_high"]})
    return rows
