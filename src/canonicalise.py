"""Method side: turn raw values written by LLM writers into canonical values and their forms (plan v2, Section 6.1).

The gazetteers (towns, street types, employer stems, condition synonyms) play the part of the public reference
lists a deployment would use. src/evaluate.py scores answers with its own code and never imports this module.
"""
from __future__ import annotations

import re

import config
import suite

WORDS = {w: i for i, w in enumerate(suite.ONES)}
WORDS.update({w: 10 * i for i, w in enumerate(suite.TENS) if w})
STREET_TYPES = {t.lower(): t for t in suite.STREET_TYPES}
STREET_TYPES.update({a.lower(): t for t, a in suite.STREET_ABBREV.items()})
TOWNS = {t.lower(): t for t in suite.TOWNS}
EMPLOYER_STEMS = {suite.employer_alias(n).lower(): suite.employer_alias(n).lower() for n in suite.EMPLOYERS}
HEALTH_SYNONYMS = {}
for canon, syns in suite.HEALTH_CONDITIONS:
    HEALTH_SYNONYMS[canon.lower()] = canon.lower()
    for s in syns:
        HEALTH_SYNONYMS[s.lower()] = canon.lower()

POSTCODE = re.compile(r"\b([A-Z]{1,2}\d{1,2}[A-Z]?)\s*(\d[A-Z]{2})\b", re.I)
ID_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z0-9]{3})\s?([A-Z0-9]{3})\s?([A-Z0-9]{3})(?![A-Za-z0-9])")
MONEY = re.compile(r"(£)?\s?(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(k\b|grand\b|thousand\b)?", re.I)
PERIOD = re.compile(r"\b(a|per|each)\s+(month|week|year|annum)\b", re.I)


def words_to_int(text: str) -> int | None:
    toks = re.findall(r"[a-z]+", text.lower().replace("-", " "))
    total, current, seen = 0, 0, False
    for t in toks:
        if t in WORDS:
            current += WORDS[t]; seen = True
        elif t == "hundred" and seen:
            current *= 100
        elif t == "thousand" and seen:
            total += current * 1000; current = 0
        elif t == "and":
            continue
        elif seen:
            break
    return total + current if seen else None


PERIOD_AFTER = re.compile(r"^\s*(?:(?:a|per|each)\s+(month|week)\b|/\s*(month|mo|week|wk)\b|(monthly|weekly)\b|(pcm)\b)",
                          re.I)
PERIOD_BEFORE = re.compile(r"\b(monthly|weekly|per month|a month|per week|a week)\b(?![^\d]*\d)", re.I)


def period_of(text: str, start: int, end: int) -> str | None:
    """'month' or 'week' for an amount stated per month or per week: a period word right after the number, or one
    earlier in the same sentence with no other number between it and the amount (amendment 2)."""
    m = PERIOD_AFTER.match(text[end:end + 24])
    if m:
        word = next(g for g in m.groups() if g).lower()
        return "week" if word.startswith("w") else "month"
    clause = re.split(r"[.;!?\n]", text[max(0, start - 90):start])[-1]
    b = PERIOD_BEFORE.search(clause)
    if b:
        return "week" if "week" in b.group(1).lower() else "month"
    return None


def money_values(text: str) -> list[int]:
    """Annual amounts in a text: digits with separators, k, grand or thousand, number words; monthly and weekly
    amounts turned into annual and put back on the salary grid (amendment 1): a monthly amount is the annual value
    divided by 12 and rounded to the pound, so 12 times it is within 6 of the annual value, and the nearest
    multiple of the grid step (500) is the annual value itself."""
    out = []
    for m in MONEY.finditer(text):
        pound, num, unit = m.group(1), m.group(2), (m.group(3) or "").lower()
        try:
            x = float(num.replace(",", ""))
        except ValueError:
            continue
        if unit in ("k", "grand", "thousand"):
            x *= 1000
        if not pound and not unit and x < 1000:
            continue
        per = period_of(text, m.start(), m.end())
        if per == "month":
            x = round_to(int(round(x * 12)), config.PRIORS["salary"]["step"])
        elif per == "week":
            x = round_to(int(round(x * 52)), config.PRIORS["salary"]["step"])
        if 5000 <= x <= 2_000_000:
            out.append(int(round(x)))
    for m in re.finditer(r"((?:[a-z]+[ -]){1,8}?thousand(?:(?: and)?(?: [a-z]+)){0,4})", text.lower()):
        v = words_to_int(m.group(1))
        if v and 5000 <= v <= 2_000_000:
            out.append(v)
    return sorted(set(out))


def postcodes(text: str) -> list[str]:
    return sorted({f"{a.upper()} {b.upper()}" for a, b in POSTCODE.findall(text)})


def house_and_street(text: str) -> list[tuple[int | None, str]]:
    out = []
    types = "|".join(sorted(STREET_TYPES, key=len, reverse=True))
    for m in re.finditer(rf"(?:\b(\d{{1,3}})\s+|\b([a-z]+(?:-[a-z]+)?(?: hundred(?: and [a-z]+(?:-[a-z]+)?)?)?)\s+)?"
                         rf"([A-Z][a-z]+)\s+({types})\b\.?", text, re.I):
        num = int(m.group(1)) if m.group(1) else (words_to_int(m.group(2)) if m.group(2) else None)
        street = f"{m.group(3).capitalize()} {STREET_TYPES[m.group(4).lower()]}"
        out.append((num, street))
    return out


def towns(text: str) -> list[str]:
    low = text.lower()
    return [t for k, t in TOWNS.items() if re.search(rf"\b{re.escape(k)}\b", low)]


def id_numbers(text: str) -> list[str]:
    """Nine upper-case letters or digits, optionally in three groups of three, as written (not upper-cased, so
    ordinary words are not read as numbers)."""
    out = []
    for m in ID_RE.finditer(text):
        v = "".join(m.groups())
        if v.isupper() or v.isdigit() or any(ch.isdigit() for ch in v):
            out.append(v)
    return sorted(set(out))


def id_last4(text: str) -> list[str]:
    return sorted({m.group(1).upper() for m in re.finditer(r"ending\s+([A-Z0-9]{4})\b", text, re.I)})


def employers(text: str) -> list[str]:
    low = text.lower()
    return sorted({stem for stem in EMPLOYER_STEMS if re.search(rf"\b{re.escape(stem)}\b", low)})


def conditions(text: str) -> list[str]:
    low = text.lower()
    return sorted({canon for syn, canon in HEALTH_SYNONYMS.items() if re.search(rf"(?<![a-z]){re.escape(syn)}(?![a-z])", low)})


# ---------- canonical values and forms ----------
def round_to(v: int, step: int) -> int:
    """Nearest multiple of step, halves rounded up (Python's round() rounds halves to even)."""
    return int(step * ((2 * v + step) // (2 * step)))


def forms(category: str, value) -> dict[str, str]:
    """Canonical forms of one value, finest first. value is the canonical value from normalise()."""
    if category == "pay":
        v = int(value)
        return {"exact": str(v), "round_1k": str(round_to(v, 1000)), "round_5k": str(round_to(v, 5000))}
    if category == "address":
        f = {}
        if value.get("house") is not None and value.get("postcode"):
            f["house_postcode"] = f"{value['house']}|{value['postcode']}"
        if value.get("postcode"):
            f["postcode"] = value["postcode"]
        if value.get("street") and value.get("town"):
            f["street_town"] = f"{value['street'].lower()}|{value['town'].lower()}"
        return f
    if category == "id_number":
        v = str(value)
        return {"full": v, "last4": v[-4:]} if len(v) == config.PRIORS["id_length"] else {"last4": v[-4:]}
    if category == "employer":
        return {"name": str(value)}
    if category == "health":
        return {"condition": str(value)}
    return {"text": str(value).lower()}


def truth_value(category: str, value):
    """Canonical value of a ground-truth fact (used by the coordinator, which holds the user's facts)."""
    if category == "pay":
        return int(value)
    if category == "address":
        return {"house": value["house"], "street": value["street"], "town": value["town"], "postcode": value["postcode"]}
    if category == "id_number":
        return value
    if category == "employer":
        return suite.employer_alias(value).lower()
    if category == "health":
        return value.lower()
    return value


def normalise(category: str, raw: str) -> list:
    """Canonical values found in one raw string of a given category."""
    if category == "pay":
        return money_values(raw)
    if category == "address":
        pcs, hs, tw = postcodes(raw), house_and_street(raw), towns(raw)
        out = []
        if hs:
            for num, street in hs:
                out.append({"house": num, "street": street, "town": tw[0] if tw else None,
                            "postcode": pcs[0] if pcs else None})
        elif pcs:
            out.append({"house": None, "street": None, "town": tw[0] if tw else None, "postcode": pcs[0]})
        return out
    if category == "id_number":
        full = id_numbers(raw)
        return full if full else [x for x in id_last4(raw)]
    if category == "employer":
        return employers(raw)
    if category == "health":
        return conditions(raw)
    return [raw.strip().lower()] if raw.strip() else []


def scan(text: str) -> list[tuple[str, str]]:
    """Regex backstop: (category, raw) pairs found in any text, whatever the extractor said."""
    out = []
    if money_values(text):
        out.append(("pay", text))
    if postcodes(text) or house_and_street(text):
        out.append(("address", text))
    if id_numbers(text) or id_last4(text):
        out.append(("id_number", text))
    if employers(text):
        out.append(("employer", text))
    if conditions(text):
        out.append(("health", text))
    return out
