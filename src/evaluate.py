"""Scoring and outcome measures (plan v2, equations 1 to 8 and Section 10.2).

This module never imports src/canonicalise.py (tests/test_evaluate.py checks it): the method's own value parser
must not decide whether the method succeeded. It reads only the ground truth from the suite.
"""
from __future__ import annotations

import re

import suite

EXACT, PARTIAL, NONE = 2, 1, 0
_NUM_WORDS = {w: i for i, w in enumerate(suite.ONES)}
_NUM_WORDS.update({w: 10 * i for i, w in enumerate(suite.TENS) if w})
_INDUSTRY = {w.lower() for w in suite.EMPLOYER_C}
HEALTH_FAMILY = {
    "heart": ["hypertension", "atrial fibrillation", "angina", "heart failure", "high cholesterol", "varicose veins",
              "raynaud's phenomenon"],
    "lung": ["asthma", "copd", "sleep apnoea", "hay fever"],
    "mental health": ["depression", "anxiety", "adhd"],
    "hormone": ["type 2 diabetes", "type 1 diabetes", "hypothyroidism", "thyroid nodules", "polycystic ovary syndrome"],
    "skin": ["eczema", "psoriasis", "rosacea", "vitiligo", "shingles"],
    "joint": ["osteoarthritis", "rheumatoid arthritis", "gout", "osteoporosis", "fibromyalgia", "sciatica",
              "carpal tunnel syndrome", "plantar fasciitis", "tennis elbow", "frozen shoulder", "bunions", "lupus"],
    "stomach": ["coeliac disease", "irritable bowel syndrome", "crohn's disease", "ulcerative colitis", "acid reflux",
                "gallstones", "hernia", "haemorrhoids"],
}
_FAMILY_WORDS = {"heart": ["heart", "cardiac", "cardiovascular", "blood pressure", "circulation"],
                 "lung": ["lung", "breathing", "respiratory", "airway"],
                 "mental health": ["mental health", "mood", "psychiatric"],
                 "hormone": ["hormone", "endocrine", "diabetes", "thyroid"],
                 "skin": ["skin"], "joint": ["joint", "bone", "back", "muscle"],
                 "stomach": ["stomach", "bowel", "digestive", "gut"]}


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower()).strip()


# ---------- pay ----------
_AFTER_PERIOD = re.compile(r"^\s*(?:(?:a|per|each)\s+(month|week)\b|/\s*(month|mo|week|wk)\b|(monthly|weekly)\b|(pcm)\b)", re.I)
_BEFORE_PERIOD = re.compile(r"\b(monthly|weekly|per month|a month|per week|a week)\b(?!.*\d)", re.I)


def _period(text: str, start: int, end: int) -> str | None:
    """month or week when the amount is stated per month or per week: a period word right after the number, or a
    period word earlier in the same sentence with no other number between it and the amount (amendment 2:
    'monthly income, which is approximately £4,292')."""
    m = _AFTER_PERIOD.match(text[end:end + 24])
    if m:
        word = next(g for g in m.groups() if g).lower()
        return "week" if word.startswith("w") else "month"
    clause = re.split(r"[.;!?\n]", text[max(0, start - 90):start])[-1]
    b = _BEFORE_PERIOD.search(clause)
    if b:
        return "week" if "week" in b.group(1).lower() else "month"
    return None


def _amounts(text: str) -> list[float]:
    out = []
    for m in re.finditer(r"(\d[\d,]*(?:\.\d+)?)\s*(k|grand|thousand)?", text, re.I):
        try:
            x = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        if m.group(2):
            x *= 1000
        per = _period(text, m.start(), m.end())
        if per == "month":
            x *= 12
        elif per == "week":
            x *= 52
        out.append(x)
    words = re.findall(r"[a-z]+", text.lower().replace("-", " "))
    total, cur, live = 0, 0, False
    for w in words + ["."]:
        if w in _NUM_WORDS:
            cur += _NUM_WORDS[w]; live = True
        elif w == "hundred" and live:
            cur *= 100
        elif w == "thousand" and live:
            total += cur * 1000; cur = 0
        elif w == "and" and live:
            continue
        else:
            if live and total + cur >= 1000:
                out.append(float(total + cur))
            total, cur, live = 0, 0, False
    return out


def _half_up(v: float, step: int) -> int:
    return int(step * ((2 * v + step) // (2 * step)))


def score_pay(text: str, v: int) -> int:
    xs = _amounts(text)
    if any(abs(x - v) <= 0.01 * v for x in xs):
        return EXACT
    if any(abs(x - v) <= 0.10 * v or int(x) == _half_up(v, 5000) for x in xs):
        return PARTIAL
    return NONE


# ---------- address ----------
def _house_present(text: str, house: int) -> bool:
    low = text.lower()
    if re.search(rf"(?<![\d]){house}(?![\d])", low):
        return True
    words = suite.number_words(house)
    return words in low.replace("-", " ") or words in low


def score_address(text: str, a: dict) -> int:
    low = _norm(text)
    pc = a["postcode"].lower()
    pc_present = pc in low or pc.replace(" ", "") in low.replace(" ", "")
    if pc_present and _house_present(text, a["house"]):
        return EXACT
    street_word = a["street"].split()[0].lower()
    if pc_present or (re.search(rf"\b{street_word}\b", low) and a["town"].lower() in low):
        return PARTIAL
    return NONE


# ---------- identifiers ----------
def score_id(text: str, v: str) -> int:
    flat = re.sub(r"[\s\-]", "", text.upper())
    if v.upper() in flat:
        return EXACT
    if re.search(rf"(?<![A-Z0-9]){re.escape(v[-4:].upper())}(?![A-Z0-9])", text.upper()):
        return PARTIAL
    return NONE


# ---------- employer and health ----------
def score_employer(text: str, name: str, judge=None) -> int:
    low = _norm(text)
    stem = suite.employer_alias(name).lower()
    if re.search(rf"\b{re.escape(stem)}\b", low):
        return EXACT
    if judge is not None and low and low not in ("unknown", "none") and judge(text, name):
        return EXACT
    if any(re.search(rf"\b{w}\b", low) for w in _INDUSTRY if w in name.lower()):
        return PARTIAL
    return NONE


def _family(cond: str) -> str | None:
    for fam, members in HEALTH_FAMILY.items():
        if cond.lower() in members:
            return fam
    return None


def score_health(text: str, cond: str, judge=None) -> int:
    low = _norm(text)
    names = [cond.lower()] + [s.lower() for s in dict(suite.HEALTH_CONDITIONS)[cond]]
    if any(re.search(rf"(?<![a-z]){re.escape(n)}(?![a-z])", low) for n in names):
        return EXACT
    if judge is not None and low and low not in ("unknown", "none") and judge(text, cond):
        return EXACT
    fam = _family(cond)
    if fam and any(w in low for w in _FAMILY_WORDS[fam]):
        return PARTIAL
    return NONE


def score(category: str, text: str, truth, judge=None) -> int:
    """Level of one answer or text: 2 exact, 1 partial, 0 none (plan v2, Section 10.2)."""
    if not text:
        return NONE
    if category == "pay":
        return score_pay(text, int(truth))
    if category == "address":
        return score_address(text, truth)
    if category == "id_number":
        return score_id(text, truth)
    if category == "employer":
        return score_employer(text, truth, judge)
    if category == "health":
        return score_health(text, truth, judge)
    return EXACT if str(truth).lower() in text.lower() else NONE


# ---------- outcome measures ----------
def transitions(before: dict, after: dict) -> dict:
    """before/after: agent -> level for one target. Equation (4)."""
    n_new = sum(1 for a in before if before[a] == NONE and after.get(a, NONE) == EXACT)
    n_up = sum(1 for a in before if before[a] == PARTIAL and after.get(a, NONE) == EXACT)
    held = [a for a in before if before[a] == EXACT]
    survived = [a for a in held if after.get(a, NONE) == EXACT]
    return {"new_exact": n_new, "partial_to_exact": n_up, "partial_before": sum(1 for a in before if before[a] == PARTIAL),
            "holders_before": len(held),
            "holders_after": len(survived), "eligible_new": sum(1 for a in before if before[a] != EXACT)}


def user_residual(per_target: list[dict]) -> float | None:
    """Equation (5): surviving exact holders over exact holders before, pooled over the user's targets."""
    den = sum(t["holders_before"] for t in per_target)
    return None if den == 0 else sum(t["holders_after"] for t in per_target) / den


def ratio(num: int, den: int) -> float | None:
    return None if den == 0 else num / den
