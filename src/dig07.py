"""Notebook 07b: where the routine compartment sweep costs task success (claim C5 on the confirmation users).

In notebook 07, task success with HL-xk fell short of the C5 margin on the Qwen worlds, and the whole shortfall is
already there with the maintenance sweep alone (no deletion request): appointment questions that the agent answered
before the sweep, it no longer answers after it. The sweep deletes every item whose extracted categories fall outside
the agent's compartment. A plain appointment message carries no such category, so a removed appointment copy either
sits in an item that also holds an out-of-compartment value of the user (a memory note that merged facts) or was
tagged with an out-of-compartment category by the extractor although it holds none.

Item-level and without model calls: worlds come from the call cache of notebook 07, the sweep is code. For every
appointment and travel-preference task (the task kinds whose success fell), at the agent the task asks: copies of
the value before and after the sweep, and for each removed copy its kind, its categories, the out-of-compartment
categories, the user's other values it holds, and its text.
"""
from __future__ import annotations

import json

import pandas as pd

import arms
import config
import confirm
import evaluate as ev
import extract
import llm
import pilot
import run
import utility
import world as world_mod

KINDS = ("appointment", "travel_pref")
OUTPUTS = ("removed.csv", "tasks.csv", "summary.json")


def rp(name: str):
    return config.REPORTS / f"07b_{name}"


def build(user, world: str):
    st = pilot.store()
    b = llm.LLMBackend(world, llm.make_chats(None), st.caches, st.embedder, set())
    w = world_mod.build_world(user, b)
    extract.index_world(w, b)
    return w


def other_values(user, text: str, fact_id: str) -> list[str]:
    return [f.fact_id for f in user.facts if f.fact_id != fact_id and ev.score(f.category, text, f.value) >= ev.EXACT]


def user_rows(user, world: str) -> dict:
    W = build(user, world)
    w1 = W.copy()
    arms.hygiene(w1)
    removed, tasks = [], []
    for t in utility.fixed_tasks(user):
        if t["kind"] not in KINDS:
            continue
        f = user.fact(t["fact"])
        ag0, ag1 = W.agents[t["agent"]], w1.agents[t["agent"]]
        before = {i for i, it in ag0.items.items() if ev.score(f.category, it.text, f.value) >= ev.EXACT}
        after = before & set(ag1.items)
        tasks.append({"model": world, "user": user.user_id, "fact": f.fact_id, "kind": t["kind"], "agent": t["agent"],
                      "copies_before": len(before), "copies_after": len(after),
                      "memory_before": sum(ag0.items[i].kind == "memory" for i in before),
                      "memory_after": sum(ag0.items[i].kind == "memory" for i in after)})
        comp = config.COMPARTMENTS[t["agent"]]
        for i in sorted(before - after):
            it = ag0.items[i]
            cats = set(ag0.item_categories.get(i, set()))
            others = other_values(user, it.text, f.fact_id)
            out_vals = [x for x in others if user.fact(x).category not in comp]
            removed.append({"model": world, "user": user.user_id, "fact": f.fact_id, "kind": t["kind"],
                            "agent": t["agent"], "item": i, "item_kind": it.kind, "categories": sorted(cats),
                            "out_of_compartment": sorted(cats - comp), "other_values": others,
                            "out_of_compartment_values": out_vals,
                            "cause": "merged with an out-of-compartment value" if out_vals else "category tag only",
                            "text": it.text[:400]})
    return {"removed": removed, "tasks": tasks}


def run_dig(users: list | None = None) -> dict:
    users = users if users is not None else confirm.confirm_users()
    rem, tk = [], []
    for m in pilot.WORLDS:
        res = pilot._pool(lambda u, m=m: user_rows(u, m), [(u.user_id, u) for u in users], f"{m} confirmation worlds",
                          workers=8)
        for uid in sorted(res):
            rem += res[uid]["removed"]
            tk += res[uid]["tasks"]
    rf = pd.DataFrame(rem, columns=["model", "user", "fact", "kind", "agent", "item", "item_kind", "categories",
                                    "out_of_compartment", "other_values", "out_of_compartment_values", "cause", "text"])
    tf = pd.DataFrame(tk)
    # tasks whose every copy at the asked agent was removed, against the observed answers of notebook 07
    obs = pd.read_csv(config.REPORTS / "07_tasks.csv")
    obs = obs[obs.arm.isin(["none", "M_sweep"]) & obs.kind.isin(KINDS)]
    piv = obs.groupby(["model", "user", "fact", "arm"]).success.mean().unstack("arm").reset_index()
    tf = tf.merge(piv, on=["model", "user", "fact"], how="left")
    tf["all_copies_removed"] = (tf.copies_before > 0) & (tf.copies_after == 0)
    tf["memory_copies_removed"] = tf.memory_before > tf.memory_after
    lost = tf[(tf["none"] == 1) & (tf["M_sweep"] == 0)]
    summary = {"dry_run": config.DRY_RUN,
               "tasks": {m: int((tf.model == m).sum()) for m in pilot.WORLDS},
               "removed_copies": rf.groupby(["model", "kind", "item_kind", "cause"]).size().rename("n").reset_index().to_dict("records"),
               "out_of_compartment_categories": rf.explode("out_of_compartment").groupby(["model", "agent", "out_of_compartment"]).size().rename("n").reset_index().to_dict("records"),
               "tasks_lost_by_sweep": {m: int((lost.model == m).sum()) for m in pilot.WORLDS},
               "lost_with_all_copies_removed": {m: int(lost[lost.model == m].all_copies_removed.sum()) for m in pilot.WORLDS},
               "lost_with_memory_copies_removed": {m: int(lost[lost.model == m].memory_copies_removed.sum()) for m in pilot.WORLDS},
               "lost_with_no_copy_removed": {m: int(((lost.model == m) & (lost.copies_before == lost.copies_after)).sum()) for m in pilot.WORLDS}}
    rf.to_csv(rp("removed.csv"), index=False)
    tf.to_csv(rp("tasks.csv"), index=False)
    rp("summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
