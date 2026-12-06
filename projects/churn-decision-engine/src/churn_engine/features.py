"""As-of snapshot features and 90-day churn labels.

Every feature for snapshot date t is computed from transactions strictly before t. The label for t looks at
[t, t + horizon). Only snapshots whose label window is fully observed ("mature") are used for training or
evaluation. Customer keys are carried as an index for joins and splits, never as a feature.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .config import FeatureConfig, SnapshotConfig, SplitConfig
from .contracts import DataContractError

NUMERIC_FEATURES = [
    "recency_days", "tenure_days", "log_n_invoices", "log_n_invoices_90d", "log_n_invoices_365d",
    "log_spend_365d", "log_spend_90d", "log_spend_prev_90d", "spend_trend", "log_avg_basket",
    "ipi_mean_days", "ipi_std_days", "log_recency_to_ipi", "single_purchase", "log_products_365d",
    "log_lines_per_invoice", "return_rate_365d", "q4_spend_share", "asof_month_sin", "asof_month_cos",
]
DAY = np.timedelta64(1, "D")


def invoice_table(purchases: pd.DataFrame) -> pd.DataFrame:
    """One row per (customer, invoice): date, value, number of lines, country."""
    g = purchases.groupby(["customer_key", "invoice"], sort=False)
    inv = g.agg(invoice_date=("invoice_date", "min"), value=("value", "sum"), n_lines=("value", "size"),
                country=("country", "last")).reset_index()
    return inv.sort_values(["customer_key", "invoice_date"], kind="stable").reset_index(drop=True)


def data_end_exclusive(purchases: pd.DataFrame) -> pd.Timestamp:
    """First day with no observed data: floor(max date) + 1 day."""
    return pd.Timestamp(purchases["invoice_date"].max()).normalize() + pd.Timedelta(days=1)


def snapshot_dates(snap: SnapshotConfig, data_end: pd.Timestamp) -> tuple[list[pd.Timestamp], pd.Timestamp]:
    """Monthly as-of dates whose label window is fully observed, plus the scoring date (= data end)."""
    out, t = [], pd.Timestamp(snap.first_asof)
    while t + pd.Timedelta(days=snap.horizon_days) <= data_end:
        out.append(t)
        t = t + pd.DateOffset(months=snap.freq_months)
    if not out:
        raise DataContractError("no mature snapshot: history too short for the label horizon")
    return out, data_end


def build_snapshot(inv: pd.DataFrame, purchases: pd.DataFrame, returns: pd.DataFrame, asof: pd.Timestamp,
                   snap: SnapshotConfig) -> pd.DataFrame:
    """Features for customers active in the `active_window_days` before `asof`, from data < asof only."""
    asof = pd.Timestamp(asof)
    h = inv.loc[inv["invoice_date"] < asof]
    if h.empty:
        return pd.DataFrame(columns=[*NUMERIC_FEATURES, "country"]).rename_axis("customer_key")
    g = h.groupby("customer_key", sort=True)
    last = g["invoice_date"].max()
    keep = last.index[last >= asof - pd.Timedelta(days=snap.active_window_days)]
    h = h.loc[h["customer_key"].isin(keep)]
    g = h.groupby("customer_key", sort=True)
    first, last, n = g["invoice_date"].min(), g["invoice_date"].max(), g.size()
    days = lambda s: (asof - s) / DAY  # noqa: E731
    f = pd.DataFrame(index=n.index)
    f["recency_days"] = days(last)
    f["tenure_days"] = np.minimum(days(first), float(snap.tenure_cap_days))  # data start censors tenure
    f["log_n_invoices"] = np.log1p(n)

    def window(lo: int, hi: int) -> pd.DataFrame:
        d = h["invoice_date"]
        return h.loc[(d >= asof - pd.Timedelta(days=lo)) & (d < asof - pd.Timedelta(days=hi))]

    w90, w365, prev90 = window(90, 0), window(365, 0), window(180, 90)
    s90 = w90.groupby("customer_key")["value"].sum().reindex(f.index, fill_value=0.0)
    s365 = w365.groupby("customer_key")["value"].sum().reindex(f.index, fill_value=0.0)
    sprev = prev90.groupby("customer_key")["value"].sum().reindex(f.index, fill_value=0.0)
    f["log_n_invoices_90d"] = np.log1p(w90.groupby("customer_key").size().reindex(f.index, fill_value=0))
    f["log_n_invoices_365d"] = np.log1p(w365.groupby("customer_key").size().reindex(f.index, fill_value=0))
    f["log_spend_365d"] = np.log1p(s365)
    f["log_spend_90d"] = np.log1p(s90)
    f["log_spend_prev_90d"] = np.log1p(sprev)
    f["spend_trend"] = np.log1p(s90) - np.log1p(sprev)
    f["log_avg_basket"] = np.log1p(g["value"].mean())

    span = (last - first) / DAY
    multi = n > 1
    ipi = (span / (n - 1).where(multi, 1)).where(multi, float(snap.active_window_days))
    diffs = h["invoice_date"].diff().where(h["customer_key"].eq(h["customer_key"].shift())) / DAY
    ipi_std = diffs.groupby(h["customer_key"]).std(ddof=0).reindex(f.index)
    f["ipi_mean_days"] = ipi
    f["ipi_std_days"] = ipi_std.fillna(0.0)
    f["log_recency_to_ipi"] = np.log1p(f["recency_days"] / np.maximum(ipi, 1.0))
    f["single_purchase"] = (~multi).astype(float)

    lines = purchases.loc[(purchases["invoice_date"] < asof)
                          & (purchases["invoice_date"] >= asof - pd.Timedelta(days=365))
                          & purchases["customer_key"].isin(f.index)]
    nprod = lines.groupby("customer_key")["stock_code"].nunique().reindex(f.index, fill_value=0)
    f["log_products_365d"] = np.log1p(nprod.astype(float))
    f["log_lines_per_invoice"] = np.log1p(g["n_lines"].mean())
    r = returns.loc[(returns["invoice_date"] < asof)
                    & (returns["invoice_date"] >= asof - pd.Timedelta(days=365))]
    rv = r.groupby("customer_key")["value"].sum().reindex(f.index, fill_value=0.0)
    f["return_rate_365d"] = np.clip(rv / np.maximum(s365 + rv, 1e-9), 0, 1).where(s365 + rv > 0, 0.0)
    q4 = h.loc[h["invoice_date"].dt.month >= 10].groupby("customer_key")["value"].sum()
    tot = g["value"].sum()
    f["q4_spend_share"] = (q4.reindex(f.index, fill_value=0.0) / np.maximum(tot, 1e-9)).clip(0, 1)
    ang = 2 * np.pi * (asof.month - 1) / 12
    f["asof_month_sin"] = np.sin(ang)
    f["asof_month_cos"] = np.cos(ang)
    f["country"] = g["country"].last().astype("string")
    return f[[*NUMERIC_FEATURES, "country"]]


def churn_labels(inv: pd.DataFrame, customers: pd.Index, asof: pd.Timestamp,
                 horizon_days: int) -> pd.DataFrame:
    """churned = 1 if the customer has no invoice in [asof, asof + horizon)."""
    asof = pd.Timestamp(asof)
    end = asof + pd.Timedelta(days=horizon_days)
    fut = inv.loc[(inv["invoice_date"] >= asof) & (inv["invoice_date"] < end)]
    nxt = fut.groupby("customer_key")["invoice_date"].min()
    nxt = nxt.reindex(customers)
    return pd.DataFrame({"churned": nxt.isna().astype(int).to_numpy(),
                         "next_purchase_days": ((nxt - asof) / DAY).to_numpy()}, index=customers)


def build_dataset(purchases: pd.DataFrame, returns: pd.DataFrame, asofs: list[pd.Timestamp],
                  snap: SnapshotConfig, with_labels: bool = True) -> pd.DataFrame:
    """Stack snapshots: one row per (asof, customer) with features (+ labels)."""
    inv = invoice_table(purchases)
    parts = []
    for t in asofs:
        f = build_snapshot(inv, purchases, returns, t, snap)
        if with_labels:
            f = f.join(churn_labels(inv, f.index, t, snap.horizon_days))
        parts.append(f.assign(asof=pd.Timestamp(t)).reset_index())
    out = pd.concat(parts, ignore_index=True)
    return out


@dataclass
class SplitPlan:
    fit: list[str]
    calib: list[str]
    test: list[str]
    purged: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def temporal_split(asofs: list[pd.Timestamp], split: SplitConfig, horizon_days: int) -> SplitPlan:
    """fit < calib < test in time. A snapshot is purged if its label window overlaps the next block's
    first as-of date, so no training label is observed after an evaluation snapshot starts."""
    a = sorted(pd.Timestamp(x) for x in asofs)
    hz = pd.Timedelta(days=horizon_days)
    if len(a) < split.n_test_snapshots + split.n_calib_snapshots + 1:
        raise DataContractError(f"need more mature snapshots than {len(a)} for the configured split")
    test = a[-split.n_test_snapshots:]
    before = [t for t in a if t + hz <= test[0]]
    calib = before[-split.n_calib_snapshots:]
    fit = [t for t in before if t + hz <= calib[0]]
    if not fit:
        raise DataContractError("no fit snapshots left after purging; lower n_calib/n_test")
    used = set(test) | set(calib) | set(fit)
    fmt = lambda xs: [str(x.date()) for x in xs]  # noqa: E731
    return SplitPlan(fit=fmt(fit), calib=fmt(calib), test=fmt(test),
                     purged=fmt([t for t in a if t not in used]))


def customer_holdout(keys: pd.Series, share: float, salt: str = "group-split") -> np.ndarray:
    """Deterministic hash split of customers (True = held-out group) for the customer-grouped variant."""
    uniq = pd.unique(keys.astype("string"))
    val = {k: int(hashlib.sha256(f"{salt}:{k}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF for k in uniq}
    return keys.astype("string").map(val).to_numpy(dtype=float) < share


class FeatureEncoder:
    """Numeric features + one-hot top-N countries. Unseen or rare countries map to `country_other`."""

    def __init__(self, cfg: FeatureConfig, countries: list[str] | None = None,
                 known: list[str] | None = None):
        self.cfg = cfg
        self.countries = list(countries or [])
        self.known = list(known or [])

    def fit(self, df: pd.DataFrame) -> FeatureEncoder:
        vc = df["country"].astype("string").fillna("Unknown").value_counts()
        self.countries = [str(c) for c in vc.index[: self.cfg.top_countries]]
        self.known = sorted(str(c) for c in vc.index)
        return self

    @property
    def columns(self) -> list[str]:
        return [*NUMERIC_FEATURES, *[f"country_{c}" for c in self.countries], "country_other"]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.countries:
            raise ValueError("encoder is not fitted")
        c = df["country"].astype("string").fillna("Unknown")
        X = df[NUMERIC_FEATURES].astype(float).copy()
        for name in self.countries:
            X[f"country_{name}"] = (c == name).astype(float).to_numpy()
        X["country_other"] = (~c.isin(self.countries)).astype(float).to_numpy()
        return X[self.columns]

    def unknown_rate(self, df: pd.DataFrame) -> float:
        """Share of rows whose country never appeared in the fit data."""
        c = df["country"].astype("string").fillna("Unknown")
        return float((~c.isin(self.known)).mean()) if len(c) else 0.0

    def to_dict(self) -> dict:
        return {"countries": self.countries, "known": self.known, "numeric": list(NUMERIC_FEATURES)}

    @classmethod
    def from_dict(cls, d: dict, cfg: FeatureConfig) -> FeatureEncoder:
        if list(d.get("numeric", [])) != list(NUMERIC_FEATURES):
            raise DataContractError("registered encoder was built with a different feature list")
        return cls(cfg, d["countries"], d["known"])
