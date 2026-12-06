"""Probability distributions implemented from first principles (``math`` + ``numpy``).

* Normal CDF via ``math.erfc``; normal quantile via Acklam's rational approximation refined with
  Halley steps (full double precision).
* Regularized incomplete beta I_x(a, b) via the Lentz continued fraction (Numerical Recipes 6.4).
* Regularized incomplete gamma P(a, x) / Q(a, x) via the series (x < a + 1) or the continued fraction.
* Student t, chi-square, F and binomial CDFs are expressed through those two functions; the t quantile
  is found by safeguarded Newton iteration on the CDF.

Every public function accepts scalars (returns ``float``) or array-likes (returns ``np.ndarray``).
"""
from __future__ import annotations

import math

import numpy as np

_FPMIN = 1e-300
_TOL = 3e-16
_MAX_ITER = 20000
_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)


def _apply(func, *args):
    """Evaluate a scalar function elementwise with numpy broadcasting."""
    arrs = np.broadcast_arrays(*[np.asarray(a, dtype=float) for a in args])
    if arrs[0].ndim == 0:
        return float(func(*[float(a) for a in arrs]))
    flat = [a.ravel() for a in arrs]
    out = np.fromiter((func(*vals) for vals in zip(*flat)), dtype=float, count=flat[0].size)
    return out.reshape(arrs[0].shape)


# ----------------------------------------------------------------------------------------------- normal
def _norm_cdf1(x: float) -> float:
    if math.isnan(x):
        return math.nan
    return 0.5 * math.erfc(-x / _SQRT2)


def _norm_sf1(x: float) -> float:
    if math.isnan(x):
        return math.nan
    return 0.5 * math.erfc(x / _SQRT2)


_A = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02,
      -3.066479806614716e01, 2.506628277459239e00)
_B = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01,
      -1.328068155288572e01)
_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00,
      4.374664141464968e00, 2.938163982698783e00)
_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)


def _norm_ppf1(p: float) -> float:
    if math.isnan(p) or p < 0 or p > 1:
        return math.nan
    if p == 0:
        return -math.inf
    if p == 1:
        return math.inf
    plow = 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        x = ((((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5])
             / ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1))
    elif p <= 1 - plow:
        q = p - 0.5
        r = q * q
        x = ((((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r + _A[5]) * q
             / (((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r + _B[4]) * r + 1))
    else:
        q = math.sqrt(-2 * math.log1p(-p))
        x = -((((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5])
              / ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1))
    for _ in range(2):  # Halley refinement; use the tail that keeps precision
        if x > 0:
            e = (1 - p) - _norm_sf1(x)  # = Phi(x) - p
        else:
            e = _norm_cdf1(x) - p
        u = e * _SQRT2PI * math.exp(0.5 * x * x)
        x = x - u / (1 + 0.5 * x * u)
    return x


def norm_pdf(x):
    """Standard normal density."""
    return _apply(lambda v: math.exp(-0.5 * v * v) / _SQRT2PI, x)


def norm_cdf(x):
    """Standard normal CDF, Phi(x)."""
    return _apply(_norm_cdf1, x)


def norm_sf(x):
    """Standard normal survival function 1 - Phi(x), accurate in the upper tail."""
    return _apply(_norm_sf1, x)


def norm_ppf(p):
    """Standard normal quantile Phi^{-1}(p)."""
    return _apply(_norm_ppf1, p)


# ------------------------------------------------------------------------------------- incomplete beta
def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _FPMIN:
        d = _FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, _MAX_ITER + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = _FPMIN if abs(d) < _FPMIN else d
        c = 1.0 + aa / c
        c = _FPMIN if abs(c) < _FPMIN else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = _FPMIN if abs(d) < _FPMIN else d
        c = 1.0 + aa / c
        c = _FPMIN if abs(c) < _FPMIN else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _TOL:
            return h
    raise ArithmeticError(f"incomplete beta continued fraction did not converge (a={a}, b={b}, x={x})")


def _betainc1(a: float, b: float, x: float) -> float:
    if math.isnan(x) or a <= 0 or b <= 0:
        return math.nan
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def betainc(a, b, x):
    """Regularized incomplete beta function I_x(a, b)."""
    return _apply(_betainc1, a, b, x)


# ------------------------------------------------------------------------------------ incomplete gamma
def _gser(a: float, x: float) -> float:
    ap, s = a, 1.0 / a
    delta = s
    for _ in range(_MAX_ITER):
        ap += 1.0
        delta *= x / ap
        s += delta
        if abs(delta) < abs(s) * _TOL:
            return s * math.exp(-x + a * math.log(x) - math.lgamma(a))
    raise ArithmeticError("incomplete gamma series did not converge")


def _gcf(a: float, x: float) -> float:
    b = x + 1.0 - a
    c = 1.0 / _FPMIN
    d = 1.0 / b
    h = d
    for i in range(1, _MAX_ITER + 1):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = _FPMIN if abs(d) < _FPMIN else d
        c = b + an / c
        c = _FPMIN if abs(c) < _FPMIN else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _TOL:
            return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    raise ArithmeticError("incomplete gamma continued fraction did not converge")


def _gammainc_p1(a: float, x: float) -> float:
    if math.isnan(x) or a <= 0:
        return math.nan
    if x <= 0:
        return 0.0
    if math.isinf(x):
        return 1.0
    return _gser(a, x) if x < a + 1.0 else 1.0 - _gcf(a, x)


def _gammainc_q1(a: float, x: float) -> float:
    if math.isnan(x) or a <= 0:
        return math.nan
    if x <= 0:
        return 1.0
    if math.isinf(x):
        return 0.0
    return 1.0 - _gser(a, x) if x < a + 1.0 else _gcf(a, x)


def gammainc_p(a, x):
    """Regularized lower incomplete gamma P(a, x)."""
    return _apply(_gammainc_p1, a, x)


def gammainc_q(a, x):
    """Regularized upper incomplete gamma Q(a, x) = 1 - P(a, x), accurate in the tail."""
    return _apply(_gammainc_q1, a, x)


# ------------------------------------------------------------------------------------------- Student t
def _t_two_sided1(t: float, df: float) -> float:
    if math.isnan(t) or df <= 0:
        return math.nan
    if math.isinf(t):
        return 0.0
    if df > 1e7:
        return 2.0 * _norm_sf1(abs(t))
    return _betainc1(df / 2.0, 0.5, df / (df + t * t))


def _t_cdf1(t: float, df: float) -> float:
    if math.isnan(t) or df <= 0:
        return math.nan
    tail = 0.5 * _t_two_sided1(t, df)
    return 1.0 - tail if t > 0 else tail


def _t_pdf1(t: float, df: float) -> float:
    return math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
                    - (df + 1) / 2 * math.log1p(t * t / df))


def _t_ppf1(p: float, df: float) -> float:
    if math.isnan(p) or p < 0 or p > 1 or df <= 0:
        return math.nan
    if p == 0:
        return -math.inf
    if p == 1:
        return math.inf
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -_t_ppf1(1.0 - p, df)
    if df == 1:
        return math.tan(math.pi * (p - 0.5))
    if df == 2:
        return (2 * p - 1) / math.sqrt(2 * p * (1 - p))
    if df > 1e7:
        return _norm_ppf1(p)
    q = 1.0 - p  # upper-tail target
    z = _norm_ppf1(p)
    g1 = (z ** 3 + z) / 4
    g2 = (5 * z ** 5 + 16 * z ** 3 + 3 * z) / 96
    g3 = (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / 384
    t = z + g1 / df + g2 / df ** 2 + g3 / df ** 3  # Cornish-Fisher start
    lo, hi = 0.0, max(2.0 * t, 1.0)
    while 0.5 * _t_two_sided1(hi, df) > q:
        hi *= 2.0
    t = min(max(t, lo), hi)
    for _ in range(200):
        f = 0.5 * _t_two_sided1(t, df) - q  # sf(t) - q, decreasing in t
        if f > 0:
            lo = t
        else:
            hi = t
        step = -f / _t_pdf1(t, df)
        new = t - step  # sf' = -pdf
        if not (lo < new < hi):
            new = 0.5 * (lo + hi)
        if abs(new - t) <= 1e-13 * max(1.0, abs(t)):
            return new
        t = new
    return t


def t_pdf(t, df):
    """Student t density."""
    return _apply(_t_pdf1, t, df)


def t_cdf(t, df):
    """Student t CDF via I_{df/(df+t^2)}(df/2, 1/2)."""
    return _apply(_t_cdf1, t, df)


def t_sf(t, df):
    """Student t survival function."""
    return _apply(lambda v, d: _t_cdf1(-v, d), t, df)


def t_two_sided_p(t, df):
    """Two-sided p-value P(|T_df| >= |t|), computed directly (no cancellation)."""
    return _apply(_t_two_sided1, t, df)


def t_ppf(p, df):
    """Student t quantile by safeguarded Newton iteration on the CDF."""
    return _apply(_t_ppf1, p, df)


# --------------------------------------------------------------------------------------- chi-square, F
def chi2_cdf(x, k):
    """Chi-square CDF with k degrees of freedom: P(k/2, x/2)."""
    return _apply(lambda v, d: _gammainc_p1(d / 2.0, v / 2.0), x, k)


def chi2_sf(x, k):
    """Chi-square upper tail Q(k/2, x/2) (the p-value of a chi-square statistic)."""
    return _apply(lambda v, d: _gammainc_q1(d / 2.0, v / 2.0), x, k)


def _f_cdf1(x: float, d1: float, d2: float) -> float:
    if math.isnan(x):
        return math.nan
    if x <= 0:
        return 0.0
    return _betainc1(d1 / 2.0, d2 / 2.0, d1 * x / (d1 * x + d2))


def _f_sf1(x: float, d1: float, d2: float) -> float:
    if math.isnan(x):
        return math.nan
    if x <= 0:
        return 1.0
    return _betainc1(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * x))


def f_cdf(x, d1, d2):
    """F distribution CDF via I_{d1 x / (d1 x + d2)}(d1/2, d2/2)."""
    return _apply(_f_cdf1, x, d1, d2)


def f_sf(x, d1, d2):
    """F distribution upper tail."""
    return _apply(_f_sf1, x, d1, d2)


# -------------------------------------------------------------------------------------------- binomial
def _binom_cdf1(k: float, n: float, p: float) -> float:
    k = math.floor(k)
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0:
        return 1.0
    if p >= 1:
        return 0.0
    return _betainc1(n - k, k + 1.0, 1.0 - p)


def binom_cdf(k, n, p):
    """Binomial CDF P(X <= k) for X ~ Bin(n, p) via I_{1-p}(n - k, k + 1)."""
    return _apply(_binom_cdf1, k, n, p)


def binom_sf(k, n, p):
    """Binomial upper tail P(X > k)."""
    return _apply(lambda kk, nn, pp: 1.0 - _binom_cdf1(kk, nn, pp) if kk < nn else 0.0, k, n, p)


def log_comb(n, k) -> float:
    """log C(n, k) via lgamma."""
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
