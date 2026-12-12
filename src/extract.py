"""Algorithm 1: candidate extraction and canonical forms, inside each agent (and over the coordinator's outbox and
mirrored events). Extraction results are cached agent-side and purged when their items are deleted."""
from __future__ import annotations

import re

import canonicalise
import config

CHUNK = 5
PREVIOUS_WORDS = ("previous", "old", "former", "past", "earlier", "prior", "last", "ex", "used to")
SECOND_WORDS = ("second", "another", "other", "also")


def canonical_descriptor(category: str, desc: str) -> str:
    """Maps the extractor's free-text descriptor to the suite's descriptor names (used by B8, the typed-descriptor
    arm): words such as previous, old or former mean the second name; for health, second, another or other. Rows
    without a descriptor stay unmatched."""
    d = re.sub(r"\s+", " ", (desc or "").strip().lower())
    names = config.DESCRIPTORS.get(category)
    if not names or not d or d in names:
        return d
    if len(names) == 1:
        return names[0]
    words = SECOND_WORDS if category == "health" else PREVIOUS_WORDS
    return names[1] if any(re.search(rf"\b{re.escape(w)}\b", d) for w in words) else names[0]


def _rows_for(text: str, extracted: list[dict]) -> list[dict]:
    """The extractor's rows plus the regex backstop for every target category in which the extractor gave no row
    that normalises to a value (for example a salary written back as '4,292' without its 'a month')."""
    rows = list(extracted)
    seen = {(r["category"], r["raw"]) for r in rows}
    usable = {r["category"] for r in rows
              if r["category"] not in config.TARGET_CATEGORIES or canonicalise.normalise(r["category"], r["raw"])}
    for cat, raw in canonicalise.scan(text):            # regex backstop
        if (cat, raw) not in seen and cat not in usable:
            rows.append({"category": cat, "raw": raw, "descriptor": ""})
    return rows


def extract_items(texts: dict, backend) -> dict:
    """texts: id -> text. Returns id -> rows, in chunks of CHUNK texts per extractor call."""
    ids = list(texts)
    out = {}
    if getattr(backend, "regex_only", False):          # ablation of notebook 05: no LLM extractor, regex rows only
        return {i: _rows_for(texts[i], []) for i in ids}
    for k in range(0, len(ids), CHUNK):
        chunk = ids[k:k + CHUNK]
        res = backend.extract([texts[i] for i in chunk])
        for i, rows in zip(chunk, res):
            out[i] = _rows_for(texts[i], rows)
    return out


def index_agent(agent, user_id: str, backend) -> None:
    todo = {i: it.text for i, it in agent.items.items() if i not in agent.extraction}
    for i, rows in extract_items(todo, backend).items():
        agent.extraction[i] = rows
    agent.candidates.clear(); agent.item_categories.clear(); agent.row_descriptors.clear()
    for i, rows in agent.extraction.items():
        cats = set()
        for r in rows:
            cat = r["category"]
            cats.add(cat)
            if cat not in config.TARGET_CATEGORIES:
                continue
            for val in canonicalise.normalise(cat, r["raw"]):
                for form, fv in canonicalise.forms(cat, val).items():
                    agent.candidates.setdefault((cat, form), {}).setdefault(fv, set()).add(i)
                    agent.row_descriptors.setdefault((cat, form, fv), set()).add(
                        canonical_descriptor(cat, r.get("descriptor", "")))
        agent.item_categories[i] = cats


def index_world(w, backend) -> None:
    for a in w.agents.values():
        index_agent(a, w.user.user_id, backend)
    todo = {e: w.events[e]["text"] for e in w.events if e not in w.coord_extraction}
    w.coord_extraction.update(extract_items(todo, backend))


def event_forms(w, event_id: str) -> dict:
    """(category, form) -> set of form values recognised in one event by the coordinator's extractor."""
    out = {}
    for r in w.coord_extraction.get(event_id, []):
        cat = r["category"]
        if cat not in config.TARGET_CATEGORIES:
            continue
        for val in canonicalise.normalise(cat, r["raw"]):
            for form, fv in canonicalise.forms(cat, val).items():
                out.setdefault((cat, form), set()).add(fv)
    return out
