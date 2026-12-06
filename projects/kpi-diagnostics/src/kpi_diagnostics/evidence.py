"""Evidence layer: uncertainty, sanity regression, designs for policy events, and falsification tests.

Labelling rule: a contribution is called causal ONLY when a policy event has a comparison group and the
difference-in-differences checks pass (placebo on earlier weeks, permutation over sites). Everything else is
labelled "accounting contribution": it adds up, but it is not evidence of why.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from .config import Config
from .decompose import (
    SegmentArrays,
    _rates,
    metric_shapley,
    rate_at_constant_mix,
    simpson_check,
)

CAUSAL = "causal estimate (DiD; assumes parallel trends)"
ACCOUNTING = "accounting contribution (not causal)"


# ----------------------------------------------------------------------------- day cubes and bootstrap
def day_cube(daily: pd.DataFrame, period: str, site: np.ndarray, route: np.ndarray,
             buckets: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Packages [day, segment], costs [day, segment, bucket] and weekday per day, for one period."""
    d = daily[(daily["period"] == period) & daily["included"]]
    days = np.sort(d["business_date"].unique())
    seg_index = {(s, r): i for i, (s, r) in enumerate(zip(site, route, strict=True))}
    di = {v: i for i, v in enumerate(days)}
    n = np.zeros((len(days), len(site)))
    c = np.zeros((len(days), len(site), len(buckets)))
    rows = d[["site_id", "route_type", "business_date", "packages", *[f"{b}_cost" for b in buckets]]]
    si = np.array([seg_index.get((s, r), -1) for s, r in zip(rows["site_id"], rows["route_type"],
                                                               strict=True)])
    ti = np.array([di[v] for v in rows["business_date"].to_numpy()])
    keep = si >= 0
    np.add.at(n, (ti[keep], si[keep]), rows["packages"].to_numpy()[keep])
    for j, b in enumerate(buckets):
        np.add.at(c[:, :, j], (ti[keep], si[keep]), rows[f"{b}_cost"].to_numpy()[keep])
    dow = pd.DatetimeIndex(days).dayofweek.to_numpy() if len(days) else np.zeros(0, int)
    return n, c, dow


def strat_index(rng: np.random.Generator, dow: np.ndarray) -> np.ndarray:
    """Resample days with replacement WITHIN each weekday, so every draw keeps the weekday mix."""
    out = []
    for d in np.unique(dow):
        pos = np.flatnonzero(dow == d)
        out.append(rng.choice(pos, size=len(pos), replace=True))
    return np.concatenate(out) if out else np.zeros(0, int)


def did_att(a: SegmentArrays, treated: list[str]) -> dict:
    """Route-stratified ratio DiD for the sites in ``treated``.

    Counterfactual comparison rate of a treated segment = its base rate x the comparison/base ratio of
    control segments with the same route type. ATT on the metric is the treated excess cost per package of
    ALL comparison-period packages, so it is in the same units as the decomposition.
    """
    r0 = _rates(a.n0, a.c0, a.n1, a.c1).sum(axis=1)
    tr = np.isin(a.site, treated)
    excess, cf_cost = 0.0, 0.0
    used = 0
    for route in np.unique(a.route):
        ctrl = (~tr) & (a.route == route) & (a.n0 > 0) & (a.n1 > 0)
        tm = tr & (a.route == route) & (a.n0 > 0) & (a.n1 > 0)
        if ctrl.sum() == 0 or tm.sum() == 0:
            continue
        g = (a.c1[ctrl].sum() / a.n1[ctrl].sum()) / (a.c0[ctrl].sum() / a.n0[ctrl].sum())
        cf = a.n1[tm] * r0[tm] * g
        excess += float(a.c1[tm].sum() - cf.sum())
        cf_cost += float(cf.sum())
        used += 1
    if used == 0:
        return {"att_metric": float("nan"), "att_pct_on_treated": float("nan")}
    return {"att_metric": excess / float(a.n1.sum()), "att_pct_on_treated": excess / cf_cost}


def _arrays(template: SegmentArrays, n0, c0, n1, c1) -> SegmentArrays:
    return SegmentArrays(site=template.site, route=template.route, buckets=template.buckets,
                         n0=n0, n1=n1, c0=c0, c1=c1)


def _stats(a: SegmentArrays, treated_sets: dict[str, list[str]], ctrl_sites: list[str]) -> dict:
    sh = metric_shapley(a)
    f = sh["factors"]
    out = {"total_change": sh["total_change"], **{f"shapley_{k}": v for k, v in f.items()},
           "mix": f["site_mix"] + f["route_mix"],
           "rate": sum(v for k, v in f.items() if k.startswith("rate_")),
           "rate_constant_mix": rate_at_constant_mix(a)["usd_per_package"]}
    wbar = (a.n0 / a.n0.sum() + a.n1 / a.n1.sum()) / 2
    rb0 = _rates(a.n0, a.c0, a.n1, a.c1)
    rb1 = _rates(a.n1, a.c1, a.n0, a.c0)
    ctrl = np.isin(a.site, ctrl_sites)
    for j, b in enumerate(a.buckets):
        out[f"ctrl_rate_{b}"] = float(wbar[ctrl] @ (rb1[ctrl, j] - rb0[ctrl, j]))
    for g in simpson_check(a, "route_type")["groups"]:
        out[f"route_change_{g['group']}"] = g["change"]
    for ev, sites in treated_sets.items():
        out[f"did_{ev}"] = did_att(a, sites)["att_metric"]
    return out


def bootstrap(daily: pd.DataFrame, a: SegmentArrays, cfg: Config, treated_sets: dict[str, list[str]],
              ctrl_sites: list[str], n_boot: int | None = None) -> dict:
    """Day-block bootstrap within period and weekday (all segments of a day stay together). Returns CIs."""
    n_boot = n_boot or cfg.diagnostics.n_boot
    rng = np.random.default_rng(cfg.diagnostics.seed)
    n0, c0, dw0 = day_cube(daily, "base", a.site, a.route, a.buckets)
    n1, c1, dw1 = day_cube(daily, "comparison", a.site, a.route, a.buckets)
    draws: dict[str, list[float]] = {}
    for _ in range(n_boot):
        i0, i1 = strat_index(rng, dw0), strat_index(rng, dw1)
        b = _arrays(a, n0[i0].sum(0), c0[i0].sum(0), n1[i1].sum(0), c1[i1].sum(0))
        for k, v in _stats(b, treated_sets, ctrl_sites).items():
            draws.setdefault(k, []).append(v)
    point = _stats(a, treated_sets, ctrl_sites)
    q = cfg.diagnostics.alpha / 2
    out = {}
    for k, v in draws.items():
        arr = np.asarray(v, dtype=float)
        arr = arr[np.isfinite(arr)]
        lo, hi = (np.quantile(arr, [q, 1 - q]) if len(arr) else (np.nan, np.nan))
        out[k] = {"estimate": float(point[k]), "ci_low": float(lo), "ci_high": float(hi),
                  "se": float(arr.std(ddof=1)) if len(arr) > 1 else float("nan")}
    out["_n_boot"] = n_boot
    return out


# ----------------------------------------------------------------------------- regression sanity check
def _wls_cluster(y: np.ndarray, x: np.ndarray, w: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray,
                                                                                         np.ndarray]:
    sw = np.sqrt(w)
    xw, yw = x * sw[:, None], y * sw
    beta, *_ = np.linalg.lstsq(xw, yw, rcond=None)
    u = yw - xw @ beta
    bread = np.linalg.pinv(xw.T @ xw)
    meat = np.zeros((x.shape[1], x.shape[1]))
    ug = np.unique(groups)
    for g in ug:
        m = groups == g
        s = xw[m].T @ u[m]
        meat += np.outer(s, s)
    n, k = x.shape
    gc = len(ug)
    adj = gc / max(gc - 1, 1) * (n - 1) / max(n - k, 1)
    v = adj * bread @ meat @ bread
    return beta, np.sqrt(np.clip(np.diag(v), 0, None))


def regression_check(daily: pd.DataFrame, alpha: float = 0.05) -> dict:
    """WLS of log(cost/package) on a comparison-period dummy, with and without segment fixed effects.

    Without fixed effects the period coefficient mixes rate and mix. With site x route fixed effects it is
    the within-segment (constant-mix) proportional change. Weekday dummies in both. SEs clustered by site.
    """
    d = daily[daily["included"] & daily["period"].isin(["base", "comparison"]) & (daily["packages"] > 0)]
    d = d[d["total_cost"] > 0]
    y = np.log(d["total_cost"].to_numpy() / d["packages"].to_numpy())
    w = d["packages"].to_numpy(dtype=float)
    post = (d["period"] == "comparison").to_numpy(dtype=float)
    dow = pd.get_dummies(d["business_date"].dt.dayofweek, prefix="dow", drop_first=True).to_numpy(float)
    seg = pd.get_dummies(d["site_id"] + "|" + d["route_type"], drop_first=True).to_numpy(float)
    one = np.ones((len(d), 1))
    groups = d["site_id"].to_numpy()
    zc = 1.959963984540054 if abs(alpha - 0.05) < 1e-12 else _z(1 - alpha / 2)
    res = {}
    for name, x in (("pooled_no_fe", np.column_stack([one, post, dow])),
                    ("segment_fe", np.column_stack([one, post, dow, seg]))):
        beta, se = _wls_cluster(y, x, w, groups)
        b, s = float(beta[1]), float(se[1])
        res[name] = {"coef_log": b, "se": s, "pct": float(np.expm1(b)),
                     "ci_pct": [float(np.expm1(b - zc * s)), float(np.expm1(b + zc * s))]}
    res["n_rows"] = int(len(d))
    res["n_clusters"] = int(len(np.unique(groups)))
    return res


def _z(p: float) -> float:
    """Normal quantile (Acklam's rational approximation; |error| < 1.2e-9)."""
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02,
         -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01,
         -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00,
         4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    if p < 0.02425:
        q = np.sqrt(-2 * np.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > 1 - 0.02425:
        return -_z(1 - p)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


# ----------------------------------------------------------------------------- policy-event designs
def parse_events(events: pd.DataFrame, included_sites: list[str], cfg: Config) -> list[dict]:
    """Decide per event whether a comparison-group design exists."""
    out = []
    c0 = cfg.data.comparison_period[0]
    for _, ev in events.iterrows():
        sites = included_sites if str(ev["sites"]) == "ALL" else [
            s for s in str(ev["sites"]).split(";") if s in included_sites]
        controls = [s for s in included_sites if s not in sites]
        start = pd.Timestamp(ev["start_date"]).date()
        reason = None
        if len(controls) < cfg.diagnostics.did_min_controls:
            reason = f"no comparison group ({len(controls)} untreated sites)"
        elif not sites:
            reason = "no treated site in the like-for-like set"
        elif start != c0:
            reason = f"event starts {start}, not at the comparison-period start {c0}"
        out.append({"event_id": str(ev["event_id"]), "event_name": str(ev["event_name"]), "sites": sites,
                    "controls": controls, "start_date": start.isoformat(),
                    "design": reason is None, "design_reason": reason or "treated and comparison sites, "
                    "pre (base) and post (comparison) periods"})
    return out


def permutation_p(a: SegmentArrays, treated: list[str], max_combos: int = 2000) -> dict:
    """Fisher-style permutation: re-assign 'treated' to every same-size set of sites."""
    obs = did_att(a, treated)["att_metric"]
    sites = sorted(set(a.site.tolist()))
    combos = list(combinations(sites, len(treated)))[:max_combos]
    vals = np.array([did_att(a, list(c))["att_metric"] for c in combos])
    vals = vals[np.isfinite(vals)]
    p = float(np.mean(np.abs(vals) >= abs(obs) - 1e-12))
    return {"observed": obs, "n_permutations": len(vals), "p_value": p}


def window_arrays(daily: pd.DataFrame, w0: tuple, w1: tuple, buckets: list[str]) -> SegmentArrays:
    """Segment arrays for two arbitrary date windows (used for the placebo on earlier weeks)."""
    d = daily[daily["included"]]
    cols = [f"{b}_cost" for b in buckets]

    def _agg(w: tuple) -> pd.DataFrame:
        m = (d["business_date"] >= pd.Timestamp(w[0])) & (d["business_date"] <= pd.Timestamp(w[1]))
        return d.loc[m].groupby(["site_id", "route_type"])[["packages", *cols]].sum()

    g0, g1 = _agg(w0), _agg(w1)
    idx = g0.index.union(g1.index)
    g0, g1 = g0.reindex(idx, fill_value=0.0), g1.reindex(idx, fill_value=0.0)
    return SegmentArrays(site=idx.get_level_values(0).to_numpy(), route=idx.get_level_values(1).to_numpy(),
                         buckets=list(buckets), n0=g0["packages"].to_numpy(float),
                         n1=g1["packages"].to_numpy(float), c0=g0[cols].to_numpy(float),
                         c1=g1[cols].to_numpy(float))


def placebo_did(daily: pd.DataFrame, treated: list[str], cfg: Config, buckets: list[str],
                n_boot: int | None = None) -> dict:
    """Same DiD on the window before the base period vs the base period: should be ~0 if trends are
    parallel and nothing happened early (no anticipation)."""
    b0, _ = cfg.data.base_period
    length = (cfg.data.base_period[1] - b0).days + 1
    start = pd.Timestamp(b0)
    w_pre = (start - pd.Timedelta(days=length), start - pd.Timedelta(days=1))
    d = daily[daily["included"]]
    have = d.loc[d["business_date"] < pd.Timestamp(b0), "business_date"].nunique()
    if have < length:
        return {"att_metric": float("nan"), "ci": [float("nan"), float("nan")], "placebo_covers_zero": False,
                "reason": f"only {have} pre-base days; need {length}"}
    a = window_arrays(daily, w_pre, cfg.data.base_period, buckets)
    point = did_att(a, treated)["att_metric"]
    rng = np.random.default_rng(cfg.diagnostics.seed + 1)
    lab = daily.copy()
    lab["period"] = np.where((lab["business_date"] >= pd.Timestamp(w_pre[0]))
                             & (lab["business_date"] <= pd.Timestamp(w_pre[1])), "base",
                             np.where(lab["period"] == "base", "comparison", "other"))
    n0, c0, dw0 = day_cube(lab, "base", a.site, a.route, buckets)
    n1, c1, dw1 = day_cube(lab, "comparison", a.site, a.route, buckets)
    vals = []
    for _ in range(n_boot or cfg.diagnostics.n_boot):
        i0, i1 = strat_index(rng, dw0), strat_index(rng, dw1)
        vals.append(did_att(_arrays(a, n0[i0].sum(0), c0[i0].sum(0), n1[i1].sum(0), c1[i1].sum(0)),
                            treated)["att_metric"])
    q = cfg.diagnostics.alpha / 2
    lo, hi = np.quantile(np.asarray(vals), [q, 1 - q])
    return {"att_metric": float(point), "ci": [float(lo), float(hi)],
            "placebo_covers_zero": bool(lo <= 0 <= hi),
            "window": [str(w_pre[0].date()), str(w_pre[1].date())]}


# ----------------------------------------------------------------------------- hypotheses
def _ci(b: dict, k: str) -> tuple[float, float, float]:
    x = b[k]
    return x["estimate"], x["ci_low"], x["ci_high"]


def _verdict_sign(est: float, lo: float, hi: float, m: float, sign: int) -> str:
    """Predicted sign +1/-1. Supported: CI excludes 0 in that direction and |est| >= materiality.
    Refuted: the CI rules out a material effect in that direction. Otherwise inconclusive."""
    if sign < 0:
        est, lo, hi = -est, -hi, -lo
    if lo > 0 and est >= m:
        return "supported"
    if hi < m:
        return "refuted"
    return "inconclusive"


def evaluate_hypotheses(boot: dict, a: SegmentArrays, events: list[dict], did: dict, reclass: dict,
                        reg: dict, naive_change: float, volume_test: dict, cfg: Config) -> list[dict]:
    """Evaluate competing explanations against falsifiable predictions; rank the result."""
    m = cfg.diagnostics.materiality
    hs: list[dict] = []
    est, lo, hi = _ci(boot, "mix")
    hs.append({"id": "H1", "hypothesis": "Mix shifted toward costlier route types / sites",
               "prediction": "site + route mix contribution > 0",
               "falsification": "mix CI below materiality would refute it",
               "estimate": est, "ci": [lo, hi], "verdict": _verdict_sign(est, lo, hi, m, +1),
               "label": ACCOUNTING})
    est, lo, hi = _ci(boot, "rate_constant_mix")
    fe = reg["segment_fe"]
    v = _verdict_sign(est, lo, hi, m, +1)
    hs.append({"id": "H2", "hypothesis": "Like-for-like rates rose (rates, not mix, drove the increase)",
               "prediction": "rate at constant (base) mix > 0; fixed-effects period coefficient > 0",
               "falsification": "if rates did not rise, rate-at-constant-mix CI is at or below zero",
               "estimate": est, "ci": [lo, hi], "verdict": v, "label": ACCOUNTING,
               "evidence": f"segment-FE regression: {fe['pct']:+.2%} "
                           f"[{fe['ci_pct'][0]:+.2%}, {fe['ci_pct'][1]:+.2%}]"})
    band = "supported" if (lo > -m and hi < m) else ("refuted" if (lo > m or hi < -m) else "inconclusive")
    hs.append({"id": "H3", "hypothesis": "Mix alone explains the change",
               "prediction": "if it were only mix, rate at constant mix would be flat (|CI| within "
                             f"+/-{m:.3f} $/pkg)",
               "falsification": "rate-at-constant-mix CI entirely outside the flat band refutes it",
               "estimate": est, "ci": [lo, hi], "verdict": band, "label": ACCOUNTING})
    for ev in events:
        key = f"did_{ev['event_id']}"
        if ev["design"] and key in boot:
            est, lo, hi = _ci(boot, key)
            d = did.get(ev["event_id"], {})
            checks = d.get("placebo_covers_zero", False) and d.get("permutation", {}).get(
                "p_value", 1.0) <= cfg.diagnostics.alpha
            verdict = _verdict_sign(est, lo, hi, m, +1)
            placebo_att = d.get("placebo", {}).get("att_metric", float("nan"))
            perm_p = d.get("permutation", {}).get("p_value", float("nan"))
            hs.append({"id": f"H4_{ev['event_id']}",
                       "hypothesis": f"Event {ev['event_name']} raised cost at its sites "
                                     f"({', '.join(ev['sites'])})",
                       "prediction": "DiD ATT > 0; placebo on earlier weeks ~ 0; permutation p <= alpha",
                       "falsification": "ATT CI below materiality, or a non-zero placebo, refutes the "
                                        "causal reading",
                       "estimate": est, "ci": [lo, hi], "verdict": verdict,
                       "label": CAUSAL if checks else ACCOUNTING + " - design checks failed",
                       "evidence": f"placebo {placebo_att:+.4f}; permutation p = {perm_p:.3f}"})
        else:
            bucket = "fuel" if "fuel" in ev["event_name"] else "labor"
            est, lo, hi = _ci(boot, f"shapley_rate_{bucket}")
            hs.append({"id": f"H5_{ev['event_id']}",
                       "hypothesis": f"Event {ev['event_name']} moved the {bucket} rate",
                       "prediction": f"{bucket} rate contribution > 0",
                       "falsification": f"{bucket} rate CI below materiality refutes it",
                       "estimate": est, "ci": [lo, hi], "verdict": _verdict_sign(est, lo, hi, m, +1),
                       "label": ACCOUNTING + f" - {ev['design_reason']}"})
    est, lo, hi = _ci(boot, "ctrl_rate_labor")
    hs.append({"id": "H6", "hypothesis": "Labor productivity improved at sites without a site-level event",
               "prediction": "labor rate contribution at untreated sites < 0",
               "falsification": "CI at or above zero refutes it",
               "estimate": est, "ci": [lo, hi], "verdict": _verdict_sign(est, lo, hi, m, -1),
               "label": ACCOUNTING + " - no design (no event explains it)"})
    est, lo, hi = _ci(boot, "shapley_rate_fleet")
    eps = [e for e in reclass["episodes"] if e["zero_sum"]]
    moved = sum(e["amount_usd"] for e in eps if e["from_bucket"] == "fleet") / float(a.n1.sum())
    refute = bool(eps) and moved >= m / 2
    hs.append({"id": "H7", "hypothesis": "Fleet cost really fell",
               "prediction": "fleet contribution < 0 and not offset by another bucket",
               "falsification": "a zero-sum fleet -> other movement on the same site-days refutes it",
               "estimate": est, "ci": [lo, hi],
               "verdict": "refuted" if refute else _verdict_sign(est, lo, hi, m, -1),
               "label": ACCOUNTING,
               "evidence": f"reclass episodes: {len(eps)}; fleet booked elsewhere = {moved:.4f} $/pkg; "
                           f"fleet contribution without it = {est + moved:+.4f}"})
    est, lo, hi = _ci(boot, "total_change")
    hs.append({"id": "H8", "hypothesis": "The rise is a data artefact (duplicates, late data, time zone, "
                                         "missing site)",
               "prediction": "after cleaning, the change would be ~0",
               "falsification": "cleaned change CI above materiality refutes it",
               "estimate": est, "ci": [lo, hi],
               "verdict": "refuted" if lo > m else ("supported" if hi < m else "inconclusive"),
               "label": "data quality",
               "evidence": f"naive pipeline change {naive_change:+.4f} vs cleaned {est:+.4f} "
                           f"(artefact bias {naive_change - est:+.4f} $/pkg)"})
    hs.append({"id": "H9", "hypothesis": "Volume growth changed unit cost (scale effect)",
               "prediction": "sites with more volume growth show different like-for-like rate change",
               "falsification": "needs spread in site growth; a slope CI excluding zero would support it",
               "estimate": volume_test.get("slope", float("nan")),
               "ci": volume_test.get("ci", [float("nan"), float("nan")]),
               "verdict": volume_test["verdict"], "label": ACCOUNTING,
               "evidence": volume_test["reason"]})
    order = {"supported": 0, "inconclusive": 1, "refuted": 2}
    hs.sort(key=lambda h: (order.get(h["verdict"], 3),
                           -abs(h["estimate"]) if np.isfinite(h["estimate"]) else 0))
    for i, h in enumerate(hs, 1):
        h["rank"] = i
    return hs


def volume_scale_test(a: SegmentArrays, min_spread: float = 0.02, seed: int = 0, n_boot: int = 500) -> dict:
    """Cross-site slope of like-for-like rate change on volume growth (bootstrap over sites)."""
    sites = np.unique(a.site)
    g, rc = [], []
    for s in sites:
        m = a.site == s
        sub = SegmentArrays(site=a.site[m], route=a.route[m], buckets=a.buckets, n0=a.n0[m], n1=a.n1[m],
                            c0=a.c0[m], c1=a.c1[m])
        g.append(sub.n1.sum() / sub.n0.sum() - 1)
        rc.append(rate_at_constant_mix(sub)["pct"])
    g, rc = np.array(g), np.array(rc)
    spread = float(g.std(ddof=1))
    if spread < min_spread:
        return {"verdict": "inconclusive", "spread": spread,
                "reason": f"site volume growth barely varies (sd {spread:.1%} < {min_spread:.0%}); "
                          "a scale effect cannot be separated from the common change"}
    rng = np.random.default_rng(seed)
    slope = float(np.polyfit(g, rc, 1)[0])
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(g), len(g))
        if np.ptp(g[i]) > 0:
            bs.append(np.polyfit(g[i], rc[i], 1)[0])
    lo, hi = np.quantile(bs, [0.025, 0.975])
    verdict = "supported" if (lo > 0 or hi < 0) else "inconclusive"
    return {"verdict": verdict, "slope": slope, "ci": [float(lo), float(hi)], "spread": spread,
            "reason": f"slope {slope:+.3f} (pct rate change per unit growth), site-bootstrap CI "
                      f"[{lo:+.3f}, {hi:+.3f}]"}


def verification_plan(hyps: list[dict], events: list[dict]) -> list[dict]:
    """Turn supported explanations into an ordered list of checks/interventions to verify.

    Priority: (1) causal estimates of controllable events (cheapest to confirm with a reversal test),
    (2) large accounting contributions that need a design before anyone acts, (3) the rest.
    """
    plan = []
    ev_by_id = {e["event_id"]: e for e in events}
    for h in hyps:
        if h["verdict"] != "supported":
            continue
        if h["id"].startswith("H4_"):
            ev = ev_by_id[h["id"].split("_", 1)[1]]
            plan.append({"priority": 0, "hypothesis": h["id"], "action":
                         f"Switchback test of {ev['event_name']}: alternate the old and new process by "
                         f"week at {', '.join(ev['sites'])} for 4 weeks, comparison sites unchanged",
                         "why_first": "the only driver with a causal design; reversible and controllable",
                         "expected_effect_usd_per_package": h["estimate"],
                         "success_metric": "labor cost per package at constant route mix",
                         "stop_rule": "keep the new process only if its cost CI excludes the old cost"})
        elif h["id"] == "H1":
            plan.append({"priority": 2, "hypothesis": h["id"], "action":
                         "Treat the mix shift as demand, not inefficiency: re-forecast cost per package at "
                         "the new route mix and review pricing / surcharges for costlier route types",
                         "why_first": "largest contribution, but not a cost-efficiency problem",
                         "expected_effect_usd_per_package": h["estimate"],
                         "success_metric": "forecast error of cost per package at the new mix",
                         "stop_rule": "n/a (planning change, not an intervention test)"})
        elif h["id"].startswith("H5_"):
            plan.append({"priority": 3, "hypothesis": h["id"], "action":
                         "Confirm the fuel repricing against contract invoices (price x volume); no "
                         "comparison group exists, so only an invoice audit can verify it",
                         "why_first": "accounting contribution with no design",
                         "expected_effect_usd_per_package": h["estimate"],
                         "success_metric": "invoice fuel price change vs fuel rate change",
                         "stop_rule": "flag if the two differ by more than materiality"})
        elif h["id"] == "H6":
            plan.append({"priority": 1, "hypothesis": h["id"], "action":
                         "Find what improved labor productivity at untreated sites before crediting it; "
                         "if a practice is identified, roll it out in a staggered order so it has a "
                         "comparison group",
                         "why_first": "large saving with no design: currently unexplained",
                         "expected_effect_usd_per_package": h["estimate"],
                         "success_metric": "packages per labor hour by site and week",
                         "stop_rule": "stagger at least 3 waves so a DiD is possible"})
    plan.sort(key=lambda r: (r["priority"], -abs(r["expected_effect_usd_per_package"])))
    for i, r in enumerate(plan, 1):
        r["order"] = i
    return plan
