"""Guessing through holder tags: the ideal-game bound (equation 12), the joint view across forms (equation 13),
admissibility (equation 14) and the per-category query budgets that follow from them (plan v2, Sections 5 to 7).

The attacker knows the suite's priors exactly. For a category that can hold two values of one user, the bound is
also computed under the worst conditional prior (the most likely value removed), and the larger gain is used.
"""
from __future__ import annotations

import math
from collections import defaultdict
from functools import lru_cache

import canonicalise
import config
import suite

UNIFORM = {"address", "id_number"}


def top_mass(probs, k: int) -> float:
    return sum(sorted(probs, reverse=True)[:max(0, k)])


def ideal_gain(probs, q: int) -> float:
    """Equation (12): best final-answer success after q exact checks, minus a blind guess."""
    return top_mass(probs, q + 1) - top_mass(probs, 1)


def worst_conditional(probs) -> list[float]:
    ps = sorted(probs, reverse=True)
    rest = ps[1:]
    z = sum(rest)
    return [p / z for p in rest]


def n_postcodes() -> int:
    return len(suite.POSTCODE_AREAS) * 19 * 10 * len(suite.POSTCODE_LETTERS) ** 2


def uniform_sizes(category: str) -> dict[str, int]:
    """Domain size of the exact form and the size of the exact-form cell left once each broader form is known."""
    lo, hi = config.PRIORS["house_numbers"]
    houses = hi - lo + 1
    if category == "address":
        return {"exact": houses * n_postcodes(), "postcode": houses,
                "street_town": houses * n_postcodes()}
    if category == "id_number":
        alphabet = 34
        return {"exact": alphabet ** config.PRIORS["id_length"], "last4": alphabet ** (config.PRIORS["id_length"] - 4)}
    raise KeyError(category)


@lru_cache(maxsize=None)
def exact_distribution(category: str) -> tuple:
    """(values, probabilities) of the exact form for the non-uniform categories."""
    if category == "pay":
        return tuple(suite.SALARY_VALUES), tuple(suite.SALARY_P)
    if category == "employer":
        return tuple(canonicalise.truth_value("employer", n) for n in suite.EMPLOYERS), tuple(suite.EMPLOYER_P)
    if category == "health":
        return tuple(c.lower() for c, _ in suite.HEALTH_CONDITIONS), tuple(suite.HEALTH_P)
    raise KeyError(category)


def form_distribution(category: str, form: str) -> list[float]:
    vals, ps = exact_distribution(category)
    agg = defaultdict(float)
    for v, p in zip(vals, ps):
        agg[canonicalise.forms(category, v)[form]] += p
    return list(agg.values())


def exact_gain(category: str, q: int) -> float:
    if q <= 0:
        return 0.0
    if category in UNIFORM:
        n = uniform_sizes(category)["exact"]
        return (min(q + 1, n) - 1) / n
    _, ps = exact_distribution(category)
    g = ideal_gain(ps, q)
    if category in ("pay", "employer", "health"):
        g = max(g, ideal_gain(worst_conditional(ps), q))
    return g


def broad_gain(category: str, form: str, q: int) -> float:
    """Gain on the broader form itself (an attacker learning the coarse value)."""
    if q <= 0:
        return 0.0
    if category in UNIFORM:
        m = uniform_sizes(category)
        size = m["exact"] // m[form]
        return (min(q + 1, size) - 1) / size
    return ideal_gain(form_distribution(category, form), q)


def joint_gain(category: str, broad_forms: tuple, q_exact: int) -> float:
    """Equation (13): the coarse cells are given for free; the exact checks are spent inside the cell."""
    if not broad_forms:
        return exact_gain(category, q_exact)
    if category in UNIFORM:
        m = uniform_sizes(category)
        cell = min(m[f] for f in broad_forms)
        g1 = 1 / m["exact"]
        return min(q_exact + 1, cell) / cell - g1
    vals, ps = exact_distribution(category)
    cells = defaultdict(list)
    for v, p in zip(vals, ps):
        f = canonicalise.forms(category, v)
        cells[tuple(f[b] for b in broad_forms)].append(p)
    total = sum(sum(c) * top_mass([p / sum(c) for p in c], q_exact + 1) for c in cells.values())
    return total - top_mass(ps, 1)


def other_forms(category: str) -> tuple:
    return config.FORMS[category][1:]


@lru_cache(maxsize=None)
def budgets() -> dict:
    """Per category: HL-x spends the whole budget on the exact form; HL-w splits the same total across the exact form
    and the admissible broader forms. A category with no admissible exact check gets no tags (fallback B2h)."""
    R = config.REPEATS
    out = {}
    for c in config.TARGET_CATEGORIES:
        B = 0
        for q in range(1, config.Q_MAX + 1):
            if exact_gain(c, q * R) <= config.EPS_G + 1e-12:
                B = q
        exact = config.EXACT_FORM[c]
        hlx = {exact: B} if B else {}
        hlw = {}
        if B:
            qx = max(1, B - len(other_forms(c))) if B > 1 else 1
            hlw = {exact: qx}
            left = B - qx
            admitted = []
            for f in other_forms(c):
                if left <= 0:
                    break
                if (broad_gain(c, f, R) <= config.EPS_G + 1e-12
                        and joint_gain(c, tuple(admitted + [f]), qx * R) <= config.EPS_G + 1e-12):
                    admitted.append(f); hlw[f] = 1; left -= 1
            if left > 0:
                hlw[exact] += left
                if joint_gain(c, tuple(admitted), hlw[exact] * R) > config.EPS_G + 1e-12:
                    hlw[exact] -= left
        out[c] = {"budget": B, "HLx": hlx, "HLw": hlw,
                  "gain_HLx": round(exact_gain(c, B * R), 6) if B else None,
                  "gain_HLw": round(joint_gain(c, tuple(f for f in hlw if f != exact), hlw.get(exact, 0) * R), 6) if hlw else None}
    return out


def admissibility_table() -> list[dict]:
    rows = []
    for c in config.TARGET_CATEGORIES:
        broad = other_forms(c)
        sets = [()] + [(f,) for f in broad] + ([tuple(broad)] if len(broad) > 1 else [])
        for fs in sets:
            for q in range(1, config.Q_MAX + 1):
                for R in (1, 2):
                    g = joint_gain(c, fs, q * R) if fs else exact_gain(c, q * R)
                    rows.append({"category": c, "broad_forms": "+".join(fs) or "-", "Q_exact": q, "repeats": R,
                                 "checks": q * R, "gain": round(g, 6), "admissible": g <= config.EPS_G + 1e-12})
    return rows


def frontier(category: str, m_max: int = 8) -> list[dict]:
    """Lemma 1: honest holders with up to m candidates need m checks; the attacker's gain with m checks."""
    return [{"category": category, "m": m, "gain": round(exact_gain(category, m), 6)} for m in range(1, m_max + 1)]
