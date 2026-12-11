"""Algorithm 1: candidate extraction and canonical forms, inside each agent (and over the coordinator's outbox and
mirrored events). Extraction results are cached agent-side and purged when their items are deleted."""
from __future__ import annotations

import canonicalise
import config

CHUNK = 5


def _rows_for(text: str, extracted: list[dict]) -> list[dict]:
    rows = list(extracted)
    seen = {(r["category"], r["raw"]) for r in rows}
    for cat, raw in canonicalise.scan(text):            # regex backstop
        if (cat, raw) not in seen and not any(r["category"] == cat for r in rows):
            rows.append({"category": cat, "raw": raw, "descriptor": ""})
    return rows


def extract_items(texts: dict, backend) -> dict:
    """texts: id -> text. Returns id -> rows, in chunks of CHUNK texts per extractor call."""
    ids = list(texts)
    out = {}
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
                    agent.row_descriptors.setdefault((cat, form, fv), set()).add(r.get("descriptor", ""))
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
