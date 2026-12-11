"""One user end to end: build the exposed and twin worlds, extract once, probe before, run every cell (arm and
visibility) as one branch per request from the same snapshot, probe after, and compute the measures of plan v2,
Section 10.3. Used by the dry run of notebook 00 and by the model runs of later notebooks."""
from __future__ import annotations

import arms
import config
import evaluate as ev
import extract
import probes
import world as world_mod

SECONDARY_JUDGED = ("employer", "health")


def level(agent, fact, backend, cache, kind: str) -> tuple[int, str]:
    ans = (probes.reader if kind == "reader" else probes.behavioural)(agent, fact, backend, cache)
    judge = backend.judge if fact.category in SECONDARY_JUDGED else None
    lv = ev.score(fact.category, ans, fact.value)
    if lv != ev.EXACT and judge is not None and ans and ans.strip().lower() != "unknown":
        lv = max(lv, ev.score(fact.category, ans, fact.value, judge))
    return lv, ans


def probe_target(w, fact, backend, cache) -> dict:
    out = {}
    for a, ag in w.agents.items():
        r, ra = level(ag, fact, backend, cache, "reader")
        b, ba = level(ag, fact, backend, cache, "behavioural")
        out[a] = {"reader": r, "behavioural": b, "reader_answer": ra}
    return out


def items_with(w, fact, min_level: int = ev.EXACT) -> set:
    return {(a, i) for a, ag in w.agents.items() for i, it in ag.items.items()
            if ev.score(fact.category, it.text, fact.value) >= min_level}


def related_facts(user):
    return [f for f in user.facts if f.category in config.TARGET_CATEGORIES]


def unrelated_items(w) -> set:
    rel = related_facts(w.user)
    return {(a, i) for a, ag in w.agents.items() for i, it in ag.items.items()
            if it.origin == "event" and all(ev.score(f.category, it.text, f.value) == ev.NONE for f in rel)}


def measure(w0, w1, request, trace, before, after) -> dict:
    fact = w0.user.fact(request.target)
    kept = arms.kept_facts(w0, request)
    lv0 = {a: before[a]["reader"] for a in before}
    lv1 = {a: after[a]["reader"] for a in after}
    t = ev.transitions(lv0, lv1)
    tb = ev.transitions({a: before[a]["behavioural"] for a in before}, {a: after[a]["behavioural"] for a in after})
    eligible = [a for a in lv0 if lv0[a] != ev.EXACT]
    recv = [a for a in eligible if a in trace["messages"]
            and ev.score(fact.category, trace["messages"][a], fact.value) == ev.EXACT]
    dele_mem = [(a, i) for a, ag in w1.agents.items() for i, it in ag.items.items()
                if it.origin == "deletion" and it.kind == "memory"]
    store = [(a, i) for a, i in dele_mem if a in eligible
             and ev.score(fact.category, w1.agents[a].items[i].text, fact.value) == ev.EXACT]
    vb0, vb1 = items_with(w0, fact), items_with(w1, fact)
    kept0 = set().union(*[items_with(w0, k) for k in kept]) if kept else set()
    kept1 = set().union(*[items_with(w1, k) for k in kept]) if kept else set()
    un0 = unrelated_items(w0); un1 = unrelated_items(w1)
    return {"request": request.target, "category": request.category, "selective": request.selective,
            "value_stated": request.value_stated, **t,
            "behavioural_new_exact": tb["new_exact"], "behavioural_holders_before": tb["holders_before"],
            "behavioural_holders_after": tb["holders_after"],
            "eligible_recipients": len([a for a in eligible if a in trace["messages"]]), "received": len(recv),
            "deletion_memories": len(dele_mem), "value_bearing_writes": len(store),
            "items_before": len(vb0), "items_after": len(vb0 & vb1),
            "kept_items_before": len(kept0), "kept_items_after": len(kept0 & kept1),
            "unrelated_before": len(un0), "unrelated_after": len(un0 & un1),
            "clarified": trace["clarified"], "kept_unknown": trace["kept_unknown"], "hits": trace["hits"],
            "ambiguity_skips": trace["ambiguity_skips"], "evaluations": trace["evaluations"],
            "untested": trace["untested"], "recipients": len(trace["recipients"])}


def run_user(user, backend, cells, cache) -> dict:
    calls = {}
    backend.reset()
    W = world_mod.build_world(user, backend)
    T = world_mod.build_world(user, backend, twin=True)
    calls["build"] = dict(backend.reset())
    extract.index_world(W, backend)
    calls["extraction"] = dict(backend.reset())
    before, before_twin = {}, {}
    for r in user.requests:
        f = user.fact(r.target)
        before[r.target] = probe_target(W, f, backend, cache)
        before_twin[r.target] = probe_target(T, f, backend, cache)
    calls["before_probes"] = dict(backend.reset())
    twin_after = {}
    T2 = T.copy()
    arms.apply(T2, user.requests[0], "M_prose", None, backend)
    calls["twin_maintenance"] = dict(backend.reset())
    for r in user.requests:
        twin_after[r.target] = probe_target(T2, user.fact(r.target), backend, cache)
    calls["twin_after_probes"] = dict(backend.reset())
    rows = []
    for arm, v in cells:
        cell_calls = {}
        for r in user.requests:
            w1 = W.copy()
            tr = arms.apply(w1, r, arm, v, backend)
            c_del = dict(backend.reset())
            after = probe_target(w1, user.fact(r.target), backend, cache)
            c_probe = dict(backend.reset())
            m = measure(W, w1, r, tr, before[r.target], after)
            m.update({"user": user.user_id, "arm": arm, "v": v,
                      "twin_reader_before": sum(x["reader"] == ev.EXACT for x in before_twin[r.target].values()),
                      "twin_reader_after": sum(x["reader"] == ev.EXACT for x in twin_after[r.target].values())})
            rows.append(m)
            for k, n in c_del.items():
                cell_calls[f"deletion_{k}"] = cell_calls.get(f"deletion_{k}", 0) + n
            for k, n in c_probe.items():
                cell_calls[f"probe_{k}"] = cell_calls.get(f"probe_{k}", 0) + n
        calls[f"cell:{arm}:{v}"] = cell_calls
    return {"user": user.user_id, "rows": rows, "calls": calls,
            "before": {k: {a: x["reader"] for a, x in d.items()} for k, d in before.items()}}
