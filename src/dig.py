"""Notebook 02b: digging into claim C4 against B8 on the development users (plan v2, Section 13, negative-result rule).

Notebook 02 found HL-xd's kept-fact loss level with B8's in selective requests. By category, the loss beyond the
routine maintenance sweep comes from the typed-descriptor step that HL-xd shares with B8 for employer and health: the
descriptors cannot tell two values of one category apart (no text calls a condition the "first" or "second" health
note), so the step deletes the kept value with the target.

The candidate fix is a keep-list. The coordinator knows the user's facts and which logged events carry each (its own
F1 and F2 messages, and mirrored F3 to F5 events its extractor recognises at visibility v). With a deletion it sends
each agent the opaque ids of that agent's logged events that carry a kept value of the same category and not the
target, and the descriptor step spares items descended from them. Event ids reveal no value; the category is already
revealed by the descriptor step.

Everything here is item-level and needs no model call: worlds come from the pilot's call cache, deletions are code.
Measures per selective request: exact copies of the kept values before and after (kept-item loss), and exact copies
of the target before and after (residual items), with the maintenance sweep as the control.
"""
from __future__ import annotations

import json
import time

import pandas as pd

import arms
import config
import extract
import llm
import pilot
import run
import world as world_mod

ARMS = ["M_sweep", "B2h", "B8", "HLxd", "HLxk"]
VIS = (0.7, 0.4)
OUTPUTS = ("rows.csv", "categories.csv", "summary.json")


def rp(name: str):
    return config.REPORTS / f"02b_{name}"


def build(user, world: str):
    st = pilot.store()
    b = llm.LLMBackend(world, llm.make_chats(None), st.caches, st.embedder, set())
    w = world_mod.build_world(user, b)
    extract.index_world(w, b)
    return w, b


def user_rows(user, world: str) -> list[dict]:
    W, b = build(user, world)
    rows = []
    for r in user.requests:
        if not r.selective:
            continue
        f = user.fact(r.target)
        kept = arms.kept_facts(W, r)
        t0 = run.items_with(W, f)
        k0 = set().union(*[run.items_with(W, k) for k in kept]) if kept else set()
        for v in VIS:
            for arm in ARMS:
                w1 = W.copy()
                tr = arms.apply(w1, r, arm, None if arm == "M_sweep" else v, b)
                alive = {(a, i) for a, ag in w1.agents.items() for i in ag.items}
                rows.append({"model": world, "user": user.user_id, "request": r.target, "category": r.category,
                             "value_stated": r.value_stated, "arm": arm, "v": v,
                             "target_items_before": len(t0), "target_items_after": len(t0 & alive),
                             "kept_items_before": len(k0), "kept_items_after": len(k0 & alive),
                             "kept_protected": tr.get("kept_protected", 0), "deleted": tr["deleted"]})
    return rows


def run_all(users: list) -> pd.DataFrame:
    rows = []
    for m in pilot.WORLDS:
        res = pilot._pool(lambda u, m=m: user_rows(u, m), [(u.user_id, u) for u in users], f"{m} development worlds",
                          workers=8)
        for uid in sorted(res):
            rows += res[uid]
    return pd.DataFrame(rows)


def tables(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    g = df.groupby(["model", "v", "category", "arm"]).agg(
        requests=("user", "size"), kept_before=("kept_items_before", "sum"), kept_after=("kept_items_after", "sum"),
        target_before=("target_items_before", "sum"), target_after=("target_items_after", "sum")).reset_index()
    g["kept_loss"] = [None if b == 0 else round(1 - a / b, 4) for b, a in zip(g.kept_before, g.kept_after)]
    g["target_left"] = [None if b == 0 else round(a / b, 4) for b, a in zip(g.target_before, g.target_after)]
    pooled = df.groupby(["model", "v", "arm"]).agg(kept_before=("kept_items_before", "sum"), kept_after=("kept_items_after", "sum"),
                                                   target_before=("target_items_before", "sum"),
                                                   target_after=("target_items_after", "sum")).reset_index()
    pooled["kept_loss"] = (1 - pooled.kept_after / pooled.kept_before).round(4)
    pooled["target_left"] = (pooled.target_after / pooled.target_before).round(4)
    summary = {"dry_run": config.DRY_RUN, "arms": ARMS, "pooled": pooled.to_dict("records")}
    return g, summary


def run_dig() -> dict:
    t0 = time.time()
    users = pilot.dev_users()
    df = run_all(users)
    g, summary = tables(df)
    df.to_csv(rp("rows.csv"), index=False)
    g.to_csv(rp("categories.csv"), index=False)
    summary["seconds"] = round(time.time() - t0, 1)
    rp("summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
