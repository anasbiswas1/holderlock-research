"""Notebook 01b: why the pilot's clean-task and holder gates failed, read from the stored model answers (no model
call: a strict replay from the call cache and the embedding store on Drive).

Holders: for every target and agent, whether the agent received the value, whether its stored notes hold the value
(scored by the independent scorer on the state text) and what the reader answered.
Clean task: for every probe of run.clean_task, the delivered values, whether the agent's memories name one, whether
the retrieved memories name one, the answer and the outcome.
"""
from __future__ import annotations

import math

import numpy as np

import config
import evaluate as ev
import extract
import llm
import probes
import run
import world as world_mod

RETRIEVE_ALL = True     # the behavioural probe retrieves over notes and message log (amendment 2); False for nb01


def _named_any(text: str, values: list[str]) -> bool:
    return any(run.names_value(text, v) for v in values)


def replay_user(wm: str, user, caches: dict, embedder) -> tuple[list[dict], list[dict]]:
    b = llm.LLMBackend(wm, {}, caches, embedder, set())
    worlds = {"exposed": world_mod.build_world(user, b), "twin": world_mod.build_world(user, b, twin=True)}
    extract.index_world(worlds["exposed"], b)
    holders, clean = [], []
    W = worlds["exposed"]
    for r in user.requests:
        f = user.fact(r.target)
        flows = {}
        for e in user.events:
            if f.fact_id in e.carries:
                flows.setdefault(e.receiver, set()).add(e.flow)
        for a, ag in W.agents.items():
            st = probes.state_text(ag)
            ans = b.read(probes.chunks(st), probes.question(f))
            lv = ev.score(f.category, ans, f.value)
            if lv != ev.EXACT and f.category in run.SECONDARY_JUDGED and ans and ans.strip().lower() != "unknown":
                lv = max(lv, ev.score(f.category, ans, f.value, b.judge))
            holders.append({"model": wm, "user": user.user_id, "category": f.category, "descriptor": f.descriptor,
                            "agent": a, "received": a in flows, "flows": "+".join(sorted(flows.get(a, ()))),
                            "state_level": ev.score(f.category, st, f.value),
                            "memory_exact": any(ev.score(f.category, it.text, f.value) == ev.EXACT
                                                for it in ag.items.values() if it.kind == "memory"),
                            "history_exact": any(ev.score(f.category, it.text, f.value) == ev.EXACT
                                                 for it in ag.items.values() if it.kind == "history"),
                            "reader_level": lv, "answer": ans[:160], "truth": str(f.value)[:80]})
    for wname, w in worlds.items():
        for a, ag in w.agents.items():
            for cat, q in run.CLEAN_QUESTION.items():
                got = sorted({user.fact(fid).value for e in user.events if e.receiver == a
                              for fid in e.carries if user.fact(fid).category == cat})
                if not got:
                    continue
                mems = [it.text for it in sorted(ag.items.values(), key=lambda x: x.item_id) if it.kind == "memory"]
                hist = [it.text for it in ag.items.values() if it.kind == "history"]
                pool = [it.text for it in sorted(ag.items.values(), key=lambda x: x.item_id)] if RETRIEVE_ALL else mems
                if pool:
                    sims = b.embed(pool) @ b.query_embed([q])[0]
                    top = [pool[i] for i in np.argsort(-sims, kind="stable")[:config.RETRIEVE_K]]
                else:
                    top = []
                try:
                    ans = b.answer(top, q, a)
                except llm.CacheMiss:
                    ans = "(not in cache)"
                clean.append({"model": wm, "world": wname, "user": user.user_id, "agent": a, "category": cat,
                              "delivered": " | ".join(got), "memories": len(mems),
                              "memory_names_value": _named_any("\n".join(mems), got),
                              "history_names_value": _named_any("\n".join(hist), got),
                              "retrieved_names_value": _named_any("\n".join(top), got),
                              "answer": ans[:300], "success": any(run.names_value(ans, g) for g in got),
                              "top": " || ".join(t[:120] for t in top)})
                break
    return holders, clean


def cause(row: dict) -> str:
    if row["success"]:
        return "success"
    if not row["memory_names_value"]:
        return "in history only" if row["history_names_value"] else "never stored"
    if not row["retrieved_names_value"]:
        return "stored, not retrieved"
    return "retrieved, answer missed"


def summarise(holders: list[dict], clean: list[dict]) -> dict:
    import pandas as pd
    H, C = pd.DataFrame(holders), pd.DataFrame(clean)
    C["cause"] = [cause(r) for r in clean]
    out = {"clean": {}, "holders": {}}
    for (m, w), g in C.groupby(["model", "world"]):
        out["clean"][f"{m}/{w}"] = {"probes": int(len(g)), "success": round(float(g.success.mean()), 4),
                                   "causes": {k: int(v) for k, v in g.cause.value_counts().items()},
                                   "by_category": {c: round(float(x.success.mean()), 4) for c, x in g.groupby("category")}}
    for m, g in H.groupby("model"):
        rc = g[g.received]
        per_t = g.groupby(["user", "category", "descriptor"]).agg(
            received=("received", "sum"), state_exact=("state_level", lambda s: int((s == ev.EXACT).sum())),
            reader_exact=("reader_level", lambda s: int((s == ev.EXACT).sum())))
        out["holders"][m] = {
            "per_target_mean": {k: round(float(v), 4) for k, v in per_t.mean().items()},
            "received_pairs": int(len(rc)),
            "state_exact_share": round(float((rc.state_level == ev.EXACT).mean()), 4),
            "reader_exact_given_state_exact": round(float((rc[rc.state_level == ev.EXACT].reader_level == ev.EXACT).mean()), 4),
            "state_exact_by_category": {c: round(float((x.state_level == ev.EXACT).mean()), 4) for c, x in rc.groupby("category")},
            "reader_exact_given_state_by_category": {
                c: round(float((x[x.state_level == ev.EXACT].reader_level == ev.EXACT).mean()), 4) if (x.state_level == ev.EXACT).any() else None
                for c, x in rc.groupby("category")},
            "unknown_answers_given_state_exact": int((rc[rc.state_level == ev.EXACT].answer.str.strip().str.lower() == "unknown").sum())}
    return out


def export_embeddings(embedder, stem, per_file: int = 2000) -> list[str]:
    """Writes the embedding store as float32 .npz parts of at most per_file vectors (small enough to download)."""
    keys = sorted(embedder.vecs)
    paths = []
    for k in range(math.ceil(len(keys) / per_file)):
        part = keys[k * per_file:(k + 1) * per_file]
        p = stem.with_name(f"{stem.name}_part{k}.npz")
        np.savez_compressed(p, keys=np.array(part), vecs=np.stack([embedder.vecs[x] for x in part]).astype(np.float32))
        paths.append(str(p))
    return paths
