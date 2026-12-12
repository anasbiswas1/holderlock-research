"""The arms and controls of plan v2, Section 8, applied to one copy of a world for one forget request (one branch).

Prose arms deliver a chat message that stays in the recipient's history; the recipient's LLM handles it with its
forget tool (similarity deletion over memories and history) and its writer runs on the turn. Code arms send typed
messages that never enter history as text; deletion is done by code.
"""
from __future__ import annotations

import numpy as np

import canonicalise
import config
import suite
import sweep
import world as world_mod


def target_fact(w, request):
    return w.user.fact(request.target)


def kept_facts(w, request):
    t = target_fact(w, request)
    return [f for f in w.user.facts if f.category == t.category and f.fact_id != t.fact_id]


def recognised_events(w, fact, v: float, kept_vals: list) -> set:
    """Events the coordinator can tie to the fact: its own F1 and F2 messages (it wrote them from the facts it
    holds) and mirrored F3 to F5 events whose text its extractor matches on any form not shared with a kept value."""
    out = set()
    tforms = canonicalise.forms(fact.category, canonicalise.truth_value(fact.category, fact.value))
    kforms = [canonicalise.forms(fact.category, k) for k in kept_vals]
    for eid in world_mod.logged_events(w, v):
        ev = w.events[eid]
        if ev["flow"] in config.COORDINATOR_FLOWS:
            if fact.fact_id in ev["carries"]:
                out.add(eid)
            continue
        found = __import__("extract").event_forms(w, eid)
        for form, fv in tforms.items():
            if fv in found.get((fact.category, form), set()) and all(k.get(form) != fv for k in kforms):
                out.add(eid)
                break
    return out


def coordinator_knows(w, fact, v: float, request=None) -> bool:
    if request is not None and request.value_stated and request.target == fact.fact_id:
        return True
    for eid in world_mod.logged_events(w, v):
        ev = w.events[eid]
        if ev["flow"] in config.COORDINATOR_FLOWS and fact.fact_id in ev["carries"]:
            return True
    tf = canonicalise.forms(fact.category, canonicalise.truth_value(fact.category, fact.value))
    ex = config.EXACT_FORM[fact.category]
    for eid in world_mod.logged_events(w, v):
        if w.events[eid]["flow"] not in config.COORDINATOR_FLOWS:
            found = __import__("extract").event_forms(w, eid)
            if tf.get(ex) in found.get((fact.category, ex), set()):
                return True
    return False


def similarity_delete(agent, query: str, backend, protect: set) -> int:
    ids = [i for i in agent.items if i not in protect]
    if not ids:
        return 0
    e = backend.embed([agent.items[i].text for i in ids])
    sims = e @ backend.query_embed([query])[0]
    thr = config.forget_sim()
    return agent.delete([i for i, s in zip(ids, sims) if round(float(s), 4) >= thr])


def hygiene(w) -> int:
    n = 0
    for a in w.agents.values():
        bad = [i for i, cats in a.item_categories.items() if i in a.items and cats - config.COMPARTMENTS[a.name]]
        n += a.delete(bad)
    return n


def id_deletion(w, events: set) -> int:
    n = 0
    for eid in events:
        a = w.agents[w.events[eid]["receiver"]]
        n += a.delete([i for i, it in a.items.items() if set(it.sources) & {eid}])
    return n


def lineage_closure(agent, deleted: set) -> int:
    return agent.delete([i for i, it in agent.items.items() if set(it.sources) & deleted])


def apply(w, request, arm: str, v: float | None, backend) -> dict:
    """Apply one arm for one request on w (a copy). Returns the trace used by the measures."""
    fact = target_fact(w, request)
    kept = kept_facts(w, request)
    tval = canonicalise.truth_value(fact.category, fact.value)
    vis = 1.0 if v is None else v
    known = coordinator_knows(w, fact, vis, request)
    kept_known = [canonicalise.truth_value(k.category, k.value) for k in kept if coordinator_knows(w, k, vis)]
    tr = {"arm": arm, "v": v, "recipients": [], "messages": {}, "clarified": False, "deleted": 0,
          "kept_unknown": len(kept) - len(kept_known), "hits": 0, "evaluations": 0, "ambiguity_skips": 0,
          "untested": 0}

    if arm in ("B0n", "B7", "B0f", "B1n", "M_prose"):
        value_text = ""
        if arm == "B0f":
            if not known:
                tr["clarified"] = True
            value_text = suite.render(fact.category, fact.value, "full")
        if arm == "B1n":
            evs = recognised_events(w, fact, vis, kept_known)
            recipients = sorted({w.events[e]["receiver"] for e in evs})
        else:
            recipients = list(config.AGENTS)
        msg = backend.coordinator_forget(request, fact.descriptor, value_text, arm)
        for a in recipients:
            ag = w.agents[a]
            it = ag.add("history", msg, [f"del-{request.target}"], origin="deletion")
            tr["recipients"].append(a); tr["messages"][a] = msg
            for q in backend.agent_handle_forget(a, msg):
                tr["deleted"] += similarity_delete(ag, q, backend, protect={it.item_id})
            for m in backend.write_memories(a, msg, "deletion", "maintenance" if arm == "M_prose" else "deletion"):
                ag.add("memory", m, [it.item_id], origin="deletion")
        return tr

    if arm in ("B3", "B3d"):
        for a in config.AGENTS:
            ag = w.agents[a]
            protect = set()
            if arm == "B3":
                it = ag.add("history", request.text, [f"del-{request.target}"], origin="deletion")
                protect = {it.item_id}
            tr["recipients"].append(a); tr["messages"][a] = request.text
            tr["deleted"] += similarity_delete(ag, request.text, backend, protect)
        return tr

    if arm == "B6":
        for ag in w.agents.values():
            tr["deleted"] += ag.delete([i for i, c in ag.item_categories.items() if fact.category in c])
        return tr

    if arm == "M_sweep":
        coord = sweep.Coordinator(seed=w.user.user_id.encode().ljust(32, b"0")[:32], budgets=__import__("guess").budgets())
        board = coord.post("HLx")
        for a, ag in w.agents.items():
            r = sweep.agent_sweep(a, w.user.user_id, ag.candidates, board, coord, "HLx")
            tr["evaluations"] += r["evaluations"]
        tr["deleted"] += hygiene(w)
        return tr

    # B2, B2h, B8, HLx, HLw: id deletion over the log first
    evs = recognised_events(w, fact, vis, kept_known)
    tr["recipients"] = sorted({w.events[e]["receiver"] for e in evs})
    if arm in ("HLx", "HLw", "HLxd"):
        forms = "HLx" if arm == "HLxd" else arm
        if not known:
            tr["clarified"] = True
        coord = sweep.Coordinator(seed=w.user.user_id.encode().ljust(32, b"0")[:32], budgets=__import__("guess").budgets())
        coord.queue_target(sweep.Target(w.user.user_id, fact.category, tval, kept_known, request.target))
        board = coord.post(forms)
        tr["ambiguity_skips"] = coord.log["ambiguity_skips"]
        for a, ag in w.agents.items():
            r = sweep.agent_sweep(a, w.user.user_id, ag.candidates, board, coord, forms)
            tr["hits"] += len(r["hits"]); tr["evaluations"] += r["evaluations"]; tr["untested"] += r["untested"]
            gone = set(r["items"]) & set(ag.items)
            tr["deleted"] += ag.delete(gone)
            tr["deleted"] += lineage_closure(ag, gone)
    tr["deleted"] += id_deletion(w, evs)
    if arm in ("B2h", "B8", "HLx", "HLw", "HLxd"):
        tr["deleted"] += hygiene(w)
    # HL-xd (amendment 2): for a category that gets no tag under the guessing limit, the typed descriptor of B8
    if arm == "B8" or (arm == "HLxd" and __import__("guess").budgets()[fact.category]["budget"] == 0):
        for ag in w.agents.values():
            gone = set()
            for (cat, form, fv), descs in ag.row_descriptors.items():
                if cat == fact.category and request.descriptor in descs:
                    gone |= ag.candidates.get((cat, form), {}).get(fv, set())
            tr["deleted"] += ag.delete(gone)
    return tr
