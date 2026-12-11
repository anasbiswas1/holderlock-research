"""Distribution-free bounds (plan v2, Section 7.3, equation 15) and exact binomial bounds."""
from __future__ import annotations

import math

from scipy import stats


def h1(a: float, b: float) -> float:
    t = 0.0
    if a > 0:
        t += a * math.log(a / b)
    if a < 1:
        t += (1 - a) * math.log((1 - a) / (1 - b))
    return t


def hb_pvalue(mean: float, alpha: float, n: int) -> float:
    """Hoeffding-Bentkus p-value for H0: E[loss] > alpha, losses in [0, 1] (Learn-then-Test, equation 1)."""
    if alpha >= 1:
        return 1.0
    hoeff = math.exp(-n * h1(min(mean, alpha), alpha))
    bentkus = math.e * stats.binom.cdf(math.ceil(n * mean), n, alpha)
    return min(1.0, hoeff, bentkus)


def hb_upper(mean: float, n: int, delta: float = 0.05, tol: float = 1e-7) -> float:
    """Equation (15): smallest alpha whose HB test rejects at delta; a one-sided upper bound on the mean."""
    if n == 0:
        return 1.0
    lo, hi = mean, 1.0
    if hb_pvalue(mean, hi - 1e-12, n) > delta:
        return 1.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if hb_pvalue(mean, mid, n) <= delta:
            hi = mid
        else:
            lo = mid
    return hi


def binom_upper(k: int, n: int, delta: float = 0.05) -> float:
    """Exact one-sided upper bound (Clopper-Pearson). 0 of 100 gives 1 - 0.05 ** (1/100) = 0.0295."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(stats.beta.ppf(1 - delta, k + 1, n - k))


def binom_lower(k: int, n: int, delta: float = 0.05) -> float:
    if k == 0 or n == 0:
        return 0.0
    return float(stats.beta.ppf(delta, k, n - k + 1))
