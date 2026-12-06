"""Accounting decompositions of a weighted ratio metric (cost per package = sum cost / sum packages).

Everything here is ACCOUNTING: it splits an observed change into parts that add up exactly. It does not
say why the parts moved. Causal language is reserved for designs in ``evidence.py``.

Notation per segment s (site x route type) and period p: N_p[s] packages, C_p[s, b] cost in bucket b,
w_p[s] = N_p[s] / sum N_p (mix share) and r_p[s, b] = C_p[s, b] / N_p[s] (rate). Then
R_p = sum_s w_p[s] * sum_b r_p[s, b] + z_p, where z_p is cost booked on segments with zero packages,
per package of the period (kept explicit so zero denominators never disappear).
"""
from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np
import pandas as pd

MAX_SHAPLEY_FACTORS = 12


@dataclass
class SegmentArrays:
    """Aligned base/comparison arrays over the union of segments."""

    site: np.ndarray        # site label per segment
    route: np.ndarray       # route label per segment
    buckets: list[str]
    n0: np.ndarray          # packages, base
    n1: np.ndarray
    c0: np.ndarray          # cost [segment, bucket], base
    c1: np.ndarray

    @property
    def rate0(self) -> float:
        return float(self.c0.sum() / self.n0.sum())

    @property
    def rate1(self) -> float:
        return float(self.c1.sum() / self.n1.sum())


def arrays_from_segments(seg: pd.DataFrame, buckets: list[str]) -> SegmentArrays:
    """Build aligned arrays from a segment x period table with columns den and comp_<bucket>."""
    cols = [f"comp_{b}" for b in buckets]
    keys = seg[["site_id", "route_type"]].drop_duplicates().sort_values(["site_id", "route_type"])
    idx = pd.MultiIndex.from_frame(keys)

    def _get(period: str) -> tuple[np.ndarray, np.ndarray]:
        p = seg[seg["period"] == period].set_index(["site_id", "route_type"]).reindex(idx)
        return (p["den"].fillna(0.0).to_numpy(dtype=float),
                p[cols].fillna(0.0).to_numpy(dtype=float))

    n0, c0 = _get("base")
    n1, c1 = _get("comparison")
    if n0.sum() <= 0 or n1.sum() <= 0:
        raise ValueError("each period needs a positive package total")
    return SegmentArrays(site=keys["site_id"].to_numpy(), route=keys["route_type"].to_numpy(),
                         buckets=list(buckets), n0=n0, n1=n1, c0=c0, c1=c1)


def _rates(n: np.ndarray, c: np.ndarray, n_other: np.ndarray, c_other: np.ndarray) -> np.ndarray:
    """Per-package bucket rates; a segment with no packages borrows the other period's rate (or 0).

    Borrowing makes the rate effect of a segment that exists in only one period exactly zero, so its whole
    contribution is mix (it entered or left), which is the conventional and symmetric choice.
    """
    pos = n > 0
    r = np.zeros_like(c)
    r[pos] = c[pos] / n[pos, None]
    other = (~pos) & (n_other > 0)
    r[other] = c_other[other] / n_other[other, None]
    return r


def factor_states(a: SegmentArrays) -> dict:
    """Base and comparison values of each factor: site mix, route mix within site, bucket rates, z."""
    sites, inv = np.unique(a.site, return_inverse=True)

    def _site_tot(n: np.ndarray) -> np.ndarray:
        return np.bincount(inv, weights=n, minlength=len(sites))

    st0, st1 = _site_tot(a.n0), _site_tot(a.n1)
    s_share0, s_share1 = st0 / st0.sum(), st1 / st1.sum()

    def _route_share(n: np.ndarray, st: np.ndarray, n_o: np.ndarray, st_o: np.ndarray) -> np.ndarray:
        own = np.divide(n, st[inv], out=np.zeros_like(n), where=st[inv] > 0)
        oth = np.divide(n_o, st_o[inv], out=np.zeros_like(n), where=st_o[inv] > 0)
        return np.where(st[inv] > 0, own, oth)

    b0 = _route_share(a.n0, st0, a.n1, st1)
    b1 = _route_share(a.n1, st1, a.n0, st0)
    r0 = _rates(a.n0, a.c0, a.n1, a.c1)
    r1 = _rates(a.n1, a.c1, a.n0, a.c0)
    z0 = float(a.c0[a.n0 <= 0].sum() / a.n0.sum())
    z1 = float(a.c1[a.n1 <= 0].sum() / a.n1.sum())
    return {"inv": inv, "site_mix": (s_share0, s_share1), "route_mix": (b0, b1),
            "rates": (r0, r1), "zero_volume": (z0, z1)}


def shapley_values(value_fn, n: int) -> np.ndarray:
    """Exact Shapley values for n players given value_fn(mask: tuple[bool, ...]) -> float.

    Uses all 2^n coalitions. Efficiency (sum of values = v(all) - v(none)) holds to float precision.
    """
    if n > MAX_SHAPLEY_FACTORS:
        raise ValueError(f"exact Shapley limited to {MAX_SHAPLEY_FACTORS} factors (2^n evaluations)")
    m = 1 << n
    v = np.array([value_fn(tuple(bool(k >> i & 1) for i in range(n))) for k in range(m)])
    size = np.array([bin(k).count("1") for k in range(m)])
    w = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) if s < n else 0.0 for s in size])
    phi = np.zeros(n)
    for i in range(n):
        bit = 1 << i
        without = np.array([k for k in range(m) if not k & bit])
        phi[i] = float(np.sum(w[without] * (v[without | bit] - v[without])))
    return phi


def metric_shapley(a: SegmentArrays) -> dict:
    """Exact Shapley split of R1 - R0 over site mix, route mix, each bucket rate and zero-volume cost."""
    fs = factor_states(a)
    inv = fs["inv"]
    nb = len(a.buckets)
    names = ["site_mix", "route_mix", *[f"rate_{b}" for b in a.buckets], "zero_volume"]
    r0, r1 = fs["rates"]

    def value(mask: tuple[bool, ...]) -> float:
        s = fs["site_mix"][int(mask[0])]
        b = fs["route_mix"][int(mask[1])]
        r = np.column_stack([(r1 if mask[2 + j] else r0)[:, j] for j in range(nb)])
        z = fs["zero_volume"][int(mask[2 + nb])]
        return float(np.sum(s[inv] * b * r.sum(axis=1)) + z)

    phi = shapley_values(value, len(names))
    total = a.rate1 - a.rate0
    return {"factors": dict(zip(names, phi.tolist(), strict=True)), "total_change": total,
            "efficiency_gap": float(phi.sum() - total),
            "value_none": value((False,) * len(names)), "value_all": value((True,) * len(names))}


def _two_factor(a: SegmentArrays) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    w0, w1 = a.n0 / a.n0.sum(), a.n1 / a.n1.sum()
    r0 = _rates(a.n0, a.c0, a.n1, a.c1).sum(axis=1)
    r1 = _rates(a.n1, a.c1, a.n0, a.c0).sum(axis=1)
    fs = factor_states(a)
    z0, z1 = fs["zero_volume"]
    return w0, w1, r0, r1, z0, z1


def bridge_variants(a: SegmentArrays) -> dict:
    """Mix/rate bridges under four common conventions. All sum to the total; their splits differ."""
    w0, w1, r0, r1, z0, z1 = _two_factor(a)
    dw, dr, dz = w1 - w0, r1 - r0, z1 - z0
    out = {
        "base_weighted_rate": {"mix": float(dw @ r1), "rate": float(w0 @ dr), "interaction": 0.0},
        "comparison_weighted_rate": {"mix": float(dw @ r0), "rate": float(w1 @ dr), "interaction": 0.0},
        "three_term": {"mix": float(dw @ r0), "rate": float(w0 @ dr), "interaction": float(dw @ dr)},
        "midpoint_shapley": {"mix": float(dw @ (r0 + r1) / 2), "rate": float((w0 + w1) / 2 @ dr),
                             "interaction": 0.0},
    }
    total = a.rate1 - a.rate0
    for v in out.values():
        v["zero_volume"] = dz
        v["sum_check"] = float(v["mix"] + v["rate"] + v["interaction"] + dz - total)
    return out


def rate_at_constant_mix(a: SegmentArrays) -> dict:
    """Like-for-like rate change holding base-period mix fixed (Laspeyres index)."""
    w0, _, r0, r1, _, _ = _two_factor(a)
    lvl0, lvl1 = float(w0 @ r0), float(w0 @ r1)
    return {"usd_per_package": lvl1 - lvl0, "pct": lvl1 / lvl0 - 1.0}


def segment_drilldown(a: SegmentArrays) -> pd.DataFrame:
    """Per-segment midpoint contributions. Mix is measured against the average rate so that moving
    volume INTO a segment costlier than average shows as positive. Rows sum to the total change
    (together with the zero-volume term)."""
    w0, w1, r0, r1, _, _ = _two_factor(a)
    rb0 = _rates(a.n0, a.c0, a.n1, a.c1)
    rb1 = _rates(a.n1, a.c1, a.n0, a.c0)
    wbar, rbar = (w0 + w1) / 2, (r0 + r1) / 2
    avg = float(wbar @ rbar) / float(wbar.sum())
    df = pd.DataFrame({"site_id": a.site, "route_type": a.route, "share_base": w0, "share_comparison": w1,
                       "rate_base": r0, "rate_comparison": r1})
    df["mix_contribution"] = (w1 - w0) * (rbar - avg)
    df["rate_contribution"] = wbar * (r1 - r0)
    for j, b in enumerate(a.buckets):
        df[f"rate_{b}"] = wbar * (rb1[:, j] - rb0[:, j])
    df["total_contribution"] = df["mix_contribution"] + df["rate_contribution"]
    df["abs_total"] = df["total_contribution"].abs()
    return df.sort_values("abs_total", ascending=False).drop(columns="abs_total").reset_index(drop=True)


def rollup(drill: pd.DataFrame, by: str) -> pd.DataFrame:
    """Aggregate segment contributions to a coarser level (site_id or route_type)."""
    num = [c for c in drill.columns if c.endswith("_contribution") or c.startswith("rate_")
           and c not in ("rate_base", "rate_comparison")]
    out = drill.groupby(by, as_index=False)[num].sum()
    return out.reindex(out["total_contribution"].abs().sort_values(ascending=False).index).reset_index(
        drop=True)


def waterfall(a: SegmentArrays, shap: dict) -> list[dict]:
    """Bridge from R0 to R1 using the Shapley factors, with running totals for a waterfall chart."""
    steps = [{"label": "base", "value": a.rate0, "cumulative": a.rate0, "kind": "total"}]
    cum = a.rate0
    for k, v in shap["factors"].items():
        cum += v
        steps.append({"label": k, "value": v, "cumulative": cum, "kind": "step"})
    steps.append({"label": "comparison", "value": a.rate1, "cumulative": a.rate1, "kind": "total"})
    return steps


def total_cost_bridge(a: SegmentArrays, shap: dict) -> dict:
    """Total cost change C1 - C0 = volume effect + N_bar * (sum of metric contributions)."""
    nn0, nn1 = a.n0.sum(), a.n1.sum()
    rr0, rr1 = a.rate0, a.rate1
    nbar = (nn0 + nn1) / 2
    out = {"volume": float((nn1 - nn0) * (rr0 + rr1) / 2)}
    for k, v in shap["factors"].items():
        out[k] = float(nbar * v)
    out["total_change_usd"] = float(a.c1.sum() - a.c0.sum())
    out["sum_check"] = float(sum(v for k, v in out.items() if k != "total_change_usd")
                             - out["total_change_usd"])
    return out


def simpson_check(a: SegmentArrays, grain: str = "route_type") -> dict:
    """Detect a Simpson reversal: every group's rate moves one way while the total moves the other."""
    key = a.route if grain == "route_type" else a.site
    groups = sorted(set(key.tolist()))
    rows = []
    for g in groups:
        m = key == g
        n0, n1 = a.n0[m].sum(), a.n1[m].sum()
        if n0 <= 0 or n1 <= 0:
            continue
        g0, g1 = a.c0[m].sum() / n0, a.c1[m].sum() / n1
        rows.append({"group": g, "rate_base": float(g0), "rate_comparison": float(g1),
                     "change": float(g1 - g0), "share_base": float(n0 / a.n0.sum()),
                     "share_comparison": float(n1 / a.n1.sum())})
    total = a.rate1 - a.rate0
    signs = np.sign([r["change"] for r in rows])
    reversal = bool(len(rows) > 1 and total != 0 and np.all(signs == -np.sign(total)))
    w0 = np.array([r["share_base"] for r in rows])
    w1 = np.array([r["share_comparison"] for r in rows])
    g0 = np.array([r["rate_base"] for r in rows])
    g1 = np.array([r["rate_comparison"] for r in rows])
    mix = float((w1 - w0) @ (g0 + g1) / 2)
    rate = float((w0 + w1) / 2 @ (g1 - g0))
    expl = (f"every {grain} {'improved' if total > 0 else 'worsened'} (within-group rate effect "
            f"{rate:+.4f}) but volume moved toward costlier groups (mix effect {mix:+.4f}), so the total "
            f"moved {total:+.4f}") if reversal else "no reversal at this grain"
    return {"grain": grain, "reversal": reversal, "total_change": float(total), "groups": rows,
            "mix_effect": mix, "rate_effect": rate, "explanation": expl}
