"""Synthetic generators with known truth, in the real schemas:
* Online Retail II transactions with a latent churn time per customer and realistic dirt (cancellations,
  duplicates, missing ids, postage/fee codes, zero prices, bulk outliers, a two-sheet overlap).
* Hillstrom-style randomized email experiment with a known heterogeneous effect `true_uplift` that is
  deliberately weakest for the customers least likely to respond without the email."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SyntheticConfig

COUNTRIES = ["United Kingdom"] * 17 + ["EIRE", "Germany", "France", "USA", "RSA", "Netherlands", "Spain"]


def simulate_transactions(cfg: SyntheticConfig) -> pd.DataFrame:
    """Raw-schema transactions (Invoice, StockCode, Description, Quantity, InvoiceDate, Price,
    Customer ID, Country). The customer's true end-of-life is not included (it is not observable)."""
    rng = np.random.default_rng(cfg.seed)
    start, end = pd.Timestamp(cfg.start), pd.Timestamp(cfg.end)
    span = (end - start).days
    n = cfg.n_customers
    join = rng.uniform(0, span - 30, n)
    loyalty = rng.normal(0, 1, n)
    rate = np.exp(np.log(1 / 45) + 0.5 * loyalty + rng.normal(0, 0.4, n))  # orders per day while active
    life = rng.exponential(np.exp(5.6 + 0.6 * loyalty))
    country = rng.choice(COUNTRIES, n)
    codes = np.array([f"{20000 + i}" for i in range(300)] + ["85123A", "47566B"])
    price_of = np.round(np.exp(rng.normal(0.8, 0.7, len(codes))), 2)
    recs = []
    for i in range(n):
        t, stop = join[i], min(join[i] + life[i], span)
        while True:
            t += rng.exponential(1 / rate[i])
            if t >= stop:
                break
            k = int(rng.integers(1, 9))
            items = rng.choice(len(codes), k, replace=False)
            q = rng.geometric(0.25, k) * np.where(rng.random(k) < 0.2, 6, 1)
            for j, qq in zip(items, q, strict=True):
                recs.append((t, codes[j], int(qq), float(price_of[j]), 12000 + i, country[i]))
    df = pd.DataFrame(recs, columns=["t", "StockCode", "Quantity", "Price", "Customer ID", "Country"])
    df["_cancel"] = False
    if cfg.dirty_rows:
        df = _add_dirt(df, rng, span, codes)
    df = df.sort_values("t", kind="stable").reset_index(drop=True)
    when = start + pd.to_timedelta(np.floor(df["t"].to_numpy() * 1440), unit="min")
    df["InvoiceDate"] = when.strftime("%Y-%m-%d %H:%M:%S")
    key = df["Customer ID"].fillna(-1).astype(int).astype(str) + "|" + df["t"].round(6).astype(str)
    inv = pd.factorize(key)[0] + 489434
    prefix = np.where(df.pop("_cancel").to_numpy(), "C", "")
    df["Invoice"] = [f"{p}{v}" for p, v in zip(prefix, inv, strict=True)]
    df["Description"] = "ITEM " + df["StockCode"].astype(str)
    df = df[["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID",
             "Country", "t"]]
    if cfg.dirty_rows:  # two "sheets" whose date ranges overlap by 8 days, like the real Excel file
        cut = span / 2
        a = df.loc[df["t"] <= cut + 8]
        b = df.loc[df["t"] >= cut]
        df = pd.concat([a, b], ignore_index=True)
    return df.drop(columns="t")


def _add_dirt(df: pd.DataFrame, rng: np.random.Generator, span: float, codes: np.ndarray) -> pd.DataFrame:
    n = len(df)
    canc = df.sample(frac=0.02, random_state=int(rng.integers(1e9))).copy()
    canc["t"] = canc["t"] + rng.uniform(0.1, 5, len(canc))
    canc["Quantity"] = -canc["Quantity"]
    canc["_cancel"] = True
    dup = df.sample(frac=0.01, random_state=int(rng.integers(1e9)))
    m = max(5, n // 30)
    guests = pd.DataFrame({"t": rng.uniform(0, span, m), "StockCode": rng.choice(codes[:300], m),
                           "Quantity": rng.integers(1, 10, m), "Price": 2.5, "Customer ID": np.nan,
                           "Country": "United Kingdom", "_cancel": False})
    post = df.sample(n=max(5, n // 200), random_state=int(rng.integers(1e9))).assign(
        StockCode=lambda x: np.where(rng.random(len(x)) < 0.5, "POST", "DOT"), Quantity=1, Price=18.0)
    zero = df.sample(n=max(3, n // 500), random_state=int(rng.integers(1e9))).assign(Price=0.0)
    bulk = df.sample(n=2, random_state=int(rng.integers(1e9))).assign(Quantity=80995)
    return pd.concat([df, canc, dup, guests, post, zero, bulk], ignore_index=True)


def simulate_hillstrom(n: int, seed: int = 3) -> pd.DataFrame:
    """Hillstrom-schema randomized experiment with known effect `true_uplift` on `visit`."""
    rng = np.random.default_rng(seed)
    recency = rng.integers(1, 13, n)
    history = np.round(np.exp(rng.normal(4.8, 0.9, n)), 2)
    mens = (rng.random(n) < 0.55).astype(int)
    womens = np.where(mens == 1, (rng.random(n) < 0.4), 1).astype(int)
    newbie = (rng.random(n) < 0.5).astype(int)
    zipc = rng.choice(["Surburban", "Urban", "Rural"], n, p=[0.45, 0.4, 0.15])
    channel = rng.choice(["Web", "Phone", "Multichannel"], n, p=[0.44, 0.44, 0.12])
    seg = rng.choice(["Mens E-Mail", "Womens E-Mail", "No E-Mail"], n)
    base = 1 / (1 + np.exp(-(-1.6 - 0.12 * recency + 0.3 * np.log1p(history) / 5 + 0.3 * (channel == "Web"))))
    tau = 0.02 + 0.10 * mens * (recency <= 6) + 0.6 * base * mens * (1 - newbie) * 0.2
    tau = np.clip(tau, 0, 1 - base)
    treated = seg == "Mens E-Mail"
    p = base + np.where(treated, tau, 0.0)
    visit = (rng.random(n) < p).astype(int)
    conv = (visit * (rng.random(n) < 0.08)).astype(int)
    spend = np.round(conv * np.exp(rng.normal(4.5, 0.5, n)), 2)
    hseg = pd.cut(history, [0, 100, 200, 350, 500, 750, 1000, np.inf],
                  labels=["1) $0 - $100", "2) $100 - $200", "3) $200 - $350", "4) $350 - $500",
                          "5) $500 - $750", "6) $750 - $1,000", "7) $1,000 +"]).astype(str)
    return pd.DataFrame({"recency": recency, "history_segment": hseg, "history": history, "mens": mens,
                         "womens": womens, "zip_code": zipc, "newbie": newbie, "channel": channel,
                         "segment": seg, "visit": visit, "conversion": conv, "spend": spend,
                         "true_uplift": tau, "true_base": base})
