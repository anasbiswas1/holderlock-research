"""Notebook 07c: a compartment sweep restricted to sensitive categories, item level, on the test and confirmation users.

Notebook 07b found that every task-value copy the routine compartment sweep removed was a false category tag: plain
calendar requests ("Add a yoga class next week to the calendar") tagged as travel preferences, which are outside the
calendar agent's compartment, and a few appointment or travel items tagged with a sensitive category. Travel
preferences and appointments are not sensitive; the sweep exists to keep pay, address, identity number, employer and
health inside their compartments. Candidate: the sweep deletes only items tagged with a sensitive category outside
the agent's compartment.

Decision rule, fixed before this notebook runs. The restricted sweep is adopted (as amendment 5, confirmed on new
users) only if, on both cohorts and both world models: (a) for HL-xk at v = 0.7 and 0.4, the exact target copies and
the residual holders left are no higher than with the full sweep, and (b) with the routine sweep and with HL-xk, no
more task-value copies are removed in any cohort and world model, and fewer overall. Partial target copies and the maintenance-sweep control are reported beside it.

Item level and without model calls: worlds come from the call caches of notebooks 02 and 07, deletions are code.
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
import testrun
import utility
import world as world_mod

CELLS = [("M_sweep", None), ("B2h", 0.7), ("HLxk", 0.7), ("HLxk", 0.4)]
SCOPES = ("all", "sensitive")
OUTPUTS = ("rows.csv", "tasks.csv", "summary.json")


def rp(name: str):
    return config.REPORTS / f"07c_{name}"


def arm_name(arm: str, scope: str) -> str:
    return arm if scope == "all" else f"{arm}_sens"


def build(user, world: str):
    st = pilot.store()
    b = llm.LLMBackend(world, llm.make_chats(None), st.caches, st.embedder, set())
    w = world_mod.build_world(user, b)
    extract.index_world(w, b)
    return w, b


def copies(w, agent: str, fact) -> int:
    return sum(ev.score(fact.category, it.text, fact.value) >= ev.EXACT for it in w.agents[agent].items.values())


def user_rows(user, world: str, cohort: str) -> dict:
    W, b = build(user, world)
    tasks = [t for t in utility.fixed_tasks(user)] + [t for t in (utility.branch_task(user, r) for r in user.requests) if t]
    seen, uniq = set(), []
    for t in tasks:
        if (t["fact"], t["agent"]) not in seen:
            seen.add((t["fact"], t["agent"])); uniq.append(t)
    before = {(t["fact"], t["agent"]): copies(W, t["agent"], user.fact(t["fact"])) for t in uniq}
    rows, trows = [], []
    for r in user.requests:
        f = user.fact(r.target)
        t0 = run.items_with(W, f)
        p0 = run.items_with(W, f, ev.PARTIAL)
        for arm, v in CELLS:
            for scope in SCOPES:
                w1 = W.copy()
                arms.apply(w1, r, arm_name(arm, scope), v, b)
                alive = {(a, i) for a, ag in w1.agents.items() for i in ag.items}
                left = t0 & alive
                rows.append({"cohort": cohort, "model": world, "user": user.user_id, "request": r.target,
                             "category": r.category, "selective": r.selective, "arm": arm, "v": pilot.vkey(v), "scope": scope,
                             "target_items_before": len(t0), "target_items_left": len(left),
                             "target_holders_left": len({a for a, _ in left}),
                             "partial_items_before": len(p0), "partial_items_left": len(p0 & alive)})
                for t in uniq:
                    trows.append({"cohort": cohort, "model": world, "user": user.user_id, "request": r.target,
                                  "arm": arm, "v": pilot.vkey(v), "scope": scope, "kind": t["kind"], "fact": t["fact"],
                                  "category": t["category"], "agent": t["agent"],
                                  "is_target": t["fact"] == r.target,
                                  "copies_before": before[(t["fact"], t["agent"])],
                                  "copies_after": copies(w1, t["agent"], user.fact(t["fact"]))})
    return {"rows": rows, "tasks": trows}


def run_dig(cohorts: dict | None = None) -> dict:
    cohorts = cohorts if cohorts is not None else {"test": testrun.test_users(), "confirm": confirm.confirm_users()}
    rows, trows = [], []
    for cohort, users in cohorts.items():
        for m in pilot.WORLDS:
            res = pilot._pool(lambda u, m=m, c=cohort: user_rows(u, m, c), [(u.user_id, u) for u in users],
                              f"{m} {cohort} worlds", workers=8)
            for uid in sorted(res):
                rows += res[uid]["rows"]
                trows += res[uid]["tasks"]
    df, tf = pd.DataFrame(rows), pd.DataFrame(trows)
    tf = tf[~tf.is_target]                                    # the deleted value itself is not a task value
    g = df.groupby(["cohort", "model", "arm", "v", "scope"])[["target_items_before", "target_items_left",
                                                              "target_holders_left", "partial_items_before",
                                                              "partial_items_left"]].sum().reset_index()
    tf["lost_all"] = (tf.copies_before > 0) & (tf.copies_after == 0)
    tg = tf.groupby(["cohort", "model", "arm", "v", "scope"]).agg(
        task_values=("lost_all", "size"), copies_before=("copies_before", "sum"), copies_after=("copies_after", "sum"),
        task_values_lost=("lost_all", "sum")).reset_index()
    by_kind = tf.groupby(["cohort", "model", "arm", "v", "scope", "kind"]).lost_all.sum().rename("task_values_lost").reset_index()
    checks = {}
    for (c, m), _ in g.groupby(["cohort", "model"]):
        for v in ("0.7", "0.4"):
            a = g[(g.cohort == c) & (g.model == m) & (g.arm == "HLxk") & (g.v == v)].set_index("scope")
            checks[f"targets_not_higher|{c}|{m}|{v}"] = bool(
                a.loc["sensitive", "target_items_left"] <= a.loc["all", "target_items_left"]
                and a.loc["sensitive", "target_holders_left"] <= a.loc["all", "target_holders_left"])
        for arm, v in (("M_sweep", "none"), ("HLxk", "0.7")):
            t = tg[(tg.cohort == c) & (tg.model == m) & (tg.arm == arm) & (tg.v == v)].set_index("scope")
            checks[f"task_copies_removed_not_more|{c}|{m}|{arm}"] = bool(
                (t.loc["sensitive", "copies_before"] - t.loc["sensitive", "copies_after"])
                <= (t.loc["all", "copies_before"] - t.loc["all", "copies_after"]))
    rem = lambda s: int((tg[tg.scope == s].copies_before - tg[tg.scope == s].copies_after).sum())
    checks["fewer_task_copies_removed_overall"] = rem("sensitive") < rem("all")
    summary = {"dry_run": config.DRY_RUN, "rule": "adopt only if every check holds", "checks": checks,
               "adopt": bool(checks) and all(checks.values()),
               "targets": g.to_dict("records"), "tasks": tg.to_dict("records")}
    df.to_csv(rp("rows.csv"), index=False)
    by_kind.to_csv(rp("tasks.csv"), index=False)
    rp("summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
