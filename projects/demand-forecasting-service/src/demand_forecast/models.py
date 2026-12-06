"""Statistical forecasters implemented in numpy: seasonal naive, damped additive Holt-Winters (ETS) fitted
by a Nelder-Mead SSE search, and a seasonal dynamic regression (Fourier + calendar + price terms with AR
errors), the ARIMA-family stand-in."""
from __future__ import annotations

import math

import numpy as np


# ----------------------------------------------------------------------------- optimiser
def nelder_mead(f, x0, step: float = 0.5, max_iter: int = 200,
                tol: float = 1e-10) -> tuple[np.ndarray, float]:
    """Minimise f with the Nelder-Mead simplex (reflection 1, expansion 2, contraction 0.5, shrink 0.5)."""
    x0 = np.asarray(x0, float)
    n = x0.size
    pts = [x0] + [x0 + step * np.eye(n)[i] for i in range(n)]
    vals = [f(p) for p in pts]
    for _ in range(max_iter):
        order = np.argsort(vals)
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) <= tol * (abs(vals[0]) + tol):
            break
        c = np.mean(pts[:-1], axis=0)
        xr = c + (c - pts[-1])
        fr = f(xr)
        if vals[0] <= fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
            continue
        if fr < vals[0]:
            xe = c + 2.0 * (c - pts[-1])
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
            continue
        xc = c + 0.5 * (xr - c) if fr < vals[-1] else c + 0.5 * (pts[-1] - c)
        fc = f(xc)
        if fc < min(fr, vals[-1]):
            pts[-1], vals[-1] = xc, fc
            continue
        pts = [pts[0]] + [pts[0] + 0.5 * (p - pts[0]) for p in pts[1:]]
        vals = [vals[0]] + [f(p) for p in pts[1:]]
    i = int(np.argmin(vals))
    return pts[i], float(vals[i])


# ----------------------------------------------------------------------------- seasonal naive
def seasonal_naive_forecast(y: np.ndarray, h: int, m: int = 7) -> np.ndarray:
    """yhat(T + k) = y(T + k - m * ceil(k / m)); missing last-season values fall back to the recent mean."""
    y = np.asarray(y, float)
    last = y[-m:].copy()
    if not np.isfinite(last).all():
        fill = np.nanmean(y[-28:]) if np.isfinite(y[-28:]).any() else 0.0
        last = np.where(np.isfinite(last), last, fill)
    return np.maximum(np.tile(last, int(math.ceil(h / m)))[:h], 0.0)


# ----------------------------------------------------------------------------- ETS
def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(x, 30.0), -30.0)))


def ets_params(theta) -> tuple[float, float, float, float]:
    """Map unconstrained theta to (alpha, beta, gamma, phi) inside the admissible box."""
    a = 0.001 + 0.998 * _sig(theta[0])
    b = 0.001 + 0.5 * _sig(theta[1])
    g = 0.001 + 0.998 * _sig(theta[2]) * (1 - a)
    p = 0.80 + 0.18 * _sig(theta[3])
    return a, b, g, p


def _ets_init(y: list[float], m: int) -> tuple[float, float, list[float]]:
    l0 = sum(y[:m]) / m
    b0 = (sum(y[m:2 * m]) / m - l0) / m if len(y) >= 2 * m else 0.0
    return l0, b0, [v - l0 for v in y[:m]]


def ets_filter(y: list[float], m: int, alpha: float, beta: float, gamma: float, phi: float):
    """Run damped additive Holt-Winters through y; return (SSE, level, trend, seasonal ring)."""
    lvl, tr, s = _ets_init(y, m)
    sse = 0.0
    for t in range(len(y)):
        i = t % m
        st = s[i]
        yt = y[t]
        e = yt - (lvl + phi * tr + st)
        sse += e * e
        new_l = alpha * (yt - st) + (1 - alpha) * (lvl + phi * tr)
        tr = beta * (new_l - lvl) + (1 - beta) * phi * tr
        s[i] = gamma * (yt - new_l) + (1 - gamma) * st
        lvl = new_l
    return sse, lvl, tr, s


def ets_fit(y: np.ndarray, m: int = 7, max_iter: int = 250) -> dict[str, np.ndarray]:
    """Fit alpha, beta, gamma, phi by minimising one-step SSE; return a forecast-ready state."""
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    if y.size < 2 * m:
        raise ValueError(f"ETS needs at least {2 * m} observations, got {y.size}")
    yl = y.tolist()

    def obj(th):
        return ets_filter(yl, m, *ets_params(th))[0]

    th, _ = nelder_mead(obj, np.array([-1.0, -2.0, -1.5, 1.0]), step=1.0, max_iter=max_iter)
    a, b, g, p = ets_params(th)
    _sse, lvl, tr, s = ets_filter(yl, m, a, b, g, p)
    n = len(yl)
    season = np.array([s[(n + k) % m] for k in range(m)])
    return {"params": np.array([a, b, g, p]), "level": np.array([lvl]), "trend": np.array([tr]),
            "season": season}


def ets_forecast(state: dict[str, np.ndarray], h: int) -> np.ndarray:
    """Damped-trend forecast: l + (phi + ... + phi^k) b + s(k)."""
    _a, _b, _g, phi = state["params"]
    m = state["season"].size
    k = np.arange(1, h + 1)
    damp = np.cumsum(phi ** k)
    out = state["level"][0] + damp * state["trend"][0] + state["season"][(k - 1) % m]
    return np.maximum(out, 0.0)


# ----------------------------------------------------------------------------- dynamic regression
def dynreg_design(dow, doy, event_name, event_eve, peak, days_to_xmas, snap, price_index, promo_share,
                  t_index, events: list[str], weekly_k: int, yearly_k: int) -> np.ndarray:
    """Design matrix: intercept, trend, weekly + yearly Fourier, event dummies, season ramp, SNAP, price."""
    cols = [np.ones_like(t_index, dtype=float), np.asarray(t_index, float) / 365.0]
    for k in range(1, weekly_k + 1):
        cols += [np.sin(2 * np.pi * k * dow / 7), np.cos(2 * np.pi * k * dow / 7)]
    for k in range(1, yearly_k + 1):
        cols += [np.sin(2 * np.pi * k * doy / 365.25), np.cos(2 * np.pi * k * doy / 365.25)]
    for e in events:
        cols.append((event_name == e).astype(float))
    cols += [np.asarray(event_eve, float), np.asarray(peak, float),
             np.asarray(peak, float) * (1 - np.minimum(days_to_xmas, 35) / 35.0),
             np.asarray(snap, float), np.log(np.clip(price_index, 0.05, None)),
             np.asarray(promo_share, float)]
    return np.column_stack(cols)


def dynreg_fit(y: np.ndarray, X: np.ndarray, ar_order: int, ridge: float) -> dict[str, np.ndarray]:
    """Ridge-regularised OLS on the design, then AR(p) on the residuals (regression with AR errors)."""
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    Xo, yo = X[ok], y[ok]
    pen = ridge * len(yo) * np.eye(X.shape[1])
    pen[0, 0] = 0.0
    beta = np.linalg.solve(Xo.T @ Xo + pen, Xo.T @ yo)
    res = yo - Xo @ beta
    p = ar_order
    if p > 0 and res.size > 4 * p:
        L = np.column_stack([res[p - j - 1:res.size - j - 1] for j in range(p)])
        ar = np.linalg.lstsq(L, res[p:], rcond=None)[0]
        root = np.abs(np.roots(np.r_[1.0, -ar])) if np.any(ar) else np.zeros(1)
        if root.size and root.max() >= 0.999:  # keep the error process stationary
            ar = ar * 0.98 / root.max()
        last = res[-p:][::-1].copy()
    else:
        ar, last = np.zeros(max(p, 1)), np.zeros(max(p, 1))
    return {"beta": beta, "ar": ar, "last_resid": last}


def dynreg_forecast(state: dict[str, np.ndarray], X_future: np.ndarray) -> np.ndarray:
    """Regression mean plus the recursively forecast AR error (decays to zero)."""
    base = X_future @ state["beta"]
    ar, hist = state["ar"], list(state["last_resid"])
    err = np.zeros(len(base))
    for k in range(len(base)):
        e = float(np.dot(ar, hist[:ar.size]))
        err[k] = e
        hist = [e] + hist[:-1]
    return np.maximum(base + err, 0.0)
