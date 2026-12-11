"""User-clustered statistics (plan v2, Section 12). Every user carries all of its requests, agents and branches,
so resampling users keeps their dependence."""
from __future__ import annotations

import math

import numpy as np


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def studentised_lower(values, level: float = 0.95, B: int = 10000, seed: int = 0) -> dict:
    """One-sided lower bound for the mean of per-user values (a per-user contrast), studentised bootstrap."""
    x = np.asarray([v for v in values if v is not None], dtype=float)
    n = len(x)
    if n < 2:
        return {"n": n, "mean": float(x.mean()) if n else None, "lower": None}
    mean, se = x.mean(), x.std(ddof=1) / math.sqrt(n)
    if se == 0:
        return {"n": n, "mean": float(mean), "lower": float(mean), "note": "all paired differences equal"}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    xb = x[idx]
    mb = xb.mean(axis=1)
    sb = xb.std(axis=1, ddof=1) / math.sqrt(n)
    sb[sb == 0] = np.inf
    t = (mb - mean) / sb
    q = np.quantile(t[np.isfinite(t)], level)
    return {"n": n, "mean": float(mean), "lower": float(mean - q * se)}


def studentised_upper(values, level: float = 0.95, B: int = 10000, seed: int = 0) -> dict:
    r = studentised_lower([-v for v in values if v is not None], level, B, seed)
    return {"n": r["n"], "mean": None if r["mean"] is None else -r["mean"],
            "upper": None if r["lower"] is None else -r["lower"]}


def holm(pvalues: dict) -> dict:
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def bootstrap_pvalue_greater(values, margin: float, B: int = 10000, seed: int = 0) -> float:
    """One-sided studentised bootstrap p-value for H0: mean <= margin."""
    x = np.asarray([v for v in values if v is not None], dtype=float)
    n = len(x)
    if n < 2:
        return 1.0
    mean, se = x.mean(), x.std(ddof=1) / math.sqrt(n)
    if se == 0:
        return 0.0 if mean > margin else 1.0
    tobs = (mean - margin) / se
    rng = np.random.default_rng(seed)
    xb = x[rng.integers(0, n, size=(B, n))]
    sb = xb.std(axis=1, ddof=1) / math.sqrt(n)
    sb[sb == 0] = np.inf
    t = (xb.mean(axis=1) - mean) / sb
    return float((np.sum(t >= tobs) + 1) / (B + 1))
