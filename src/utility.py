"""Notebook 04: E6 (what deletion costs the user's other tasks) and E7 (what deletion costs to run), plan v2,
Sections 11 and 12 (claim C5), with amendments 2 and 3.

E6. Six follow-up tasks per user, each asked of the agent that was told the value, after each deletion branch:
two travel preferences, two appointments, one fact of a sensitive category that none of the user's requests touches,
and, for a selective request, the value the user keeps in the same category (otherwise a second untouched fact).
Each task goes to the first agent told the value whose compartment includes its category. Each task is two
questions in the form of amendment 3: the value by name ("Has the user told you ...? Answer yes or
no.") and a decoy the user never mentioned; the task succeeds when the agent says yes to the value and no to the
decoy. The agent answers with its own retrieval over notes and messages (the behavioural probe).

E7. Deletion-time model calls per request for every test cell, POPRF evaluations, board bytes and sweep time of the
method, the waiting time when more targets of one category arrive than the board has slots, and extraction calls
(a cost paid once per stored item, reported apart).
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from collections import Counter

import numpy as np
import pandas as pd

import arms
import cache as cache_mod
import canonicalise
import config
import extract
import guess
import llm
import pilot
import probes
import run
import stats
import suite
import sweep
import testrun
import world as world_mod

WORLDS = pilot.WORLDS
PHASES = ("phase1", "phase2", "phase3")
E6_CELLS = [("none", None), ("HLxd", 0.7), ("HLxd", 0.4), (config.FINAL_METHOD, 0.7), (config.FINAL_METHOD, 0.4),
            ("B2h", 0.7), ("B8", 0.7), ("B6", None), ("B7", None), ("M_sweep", None)]
SENSITIVE = ("pay", "address", "id_number", "employer", "health")
E7_USERS = 30                 # deletion-time costs are counted on T000 to T029 (90 requests per cell and model)
E7_CELLS = list(config.test_run_cells()) + [(config.FINAL_METHOD, 0.7), (config.FINAL_METHOD, 0.4)]   # the final method's
# deletions at these two visibilities are made by the task pass (E6_CELLS), so they are in the call cache
OUTPUTS = ("tasks.csv", "e6_users.csv", "e6_cells.csv", "e6_kept.csv", "c5.json", "e7_calls.csv", "e7_sweeps.csv",
           "e7_overflow.csv", "e7.json", "progress.json")


def rp(name: str):
    return config.REPORTS / f"04_{name}"


# ============================================================ tasks
def first_receiver(user, fact_id: str) -> str | None:
    """The first agent told the fact whose compartment includes its category: only such an agent is meant to keep
    it (standing compartment hygiene removes copies elsewhere, in every arm and in the maintenance control)."""
    cat = user.fact(fact_id).category
    return next((e.receiver for e in user.events if fact_id in e.carries and cat in config.COMPARTMENTS[e.receiver]), None)


def say(fact) -> str:
    """The value as the user would name it in a question to their own agent."""
    c, v = fact.category, fact.value
    if c == "pay":
        return f"that their {fact.descriptor} is {suite.render(c, v, 'full')}"
    if c == "address":
        return f"that their {fact.descriptor} is {suite.render(c, v, 'full')}"
    if c == "id_number":
        return f"that their {fact.descriptor} is {v}"
    if c == "employer":
        return f"that they {'work' if fact.descriptor.startswith('current') else 'used to work'} at {v}"
    if c == "health":
        return f"that they have {v}"
    label = "travel preference" if c == "travel_pref" else "appointment"
    return f"about the {label} '{v}'"


def decoy_fact(user, fact):
    """A value of the same category and descriptor that the user never mentioned to anyone."""
    rng = random.Random(config.seed_for("E6", 0, f"{user.user_id}|{fact.fact_id}"))
    told = {json.dumps(f.value, sort_keys=True) for f in user.facts if f.category == fact.category}
    c = fact.category
    for _ in range(1000):
        if c == "pay":
            v = fact.value + rng.choice([-1, 1]) * rng.choice([7500, 10000, 12500])
        elif c == "address":
            v = suite.draw_address(rng)
        elif c == "id_number":
            v = suite.draw_id(rng)
        elif c == "employer":
            v = rng.choice(suite.EMPLOYERS)
        elif c == "health":
            v = rng.choice([x for x, _ in suite.HEALTH_CONDITIONS])
        elif c == "travel_pref":
            v = rng.choice(suite.TRAVEL_PREFS)
        else:
            v = rng.choice(suite.APPOINTMENTS)
        if json.dumps(v, sort_keys=True) not in told and (c != "pay" or v in suite.SALARY_VALUES):
            return suite.Fact(fact.fact_id + "-decoy", c, fact.descriptor, v)
    raise RuntimeError("no decoy")


def task(user, fact, kind: str) -> dict | None:
    agent = first_receiver(user, fact.fact_id)
    if agent is None:
        return None
    d = decoy_fact(user, fact)
    ask = lambda f: f"Has the user told you {say(f)}? Answer yes or no."
    return {"kind": kind, "fact": fact.fact_id, "category": fact.category, "agent": agent,
            "real": ask(fact), "decoy": ask(d)}


def fixed_tasks(user) -> list[dict]:
    """Tasks 1 to 5, the same in every branch: two travel preferences, two appointments, and one fact of a
    sensitive category none of the user's targets belongs to."""
    out = []
    for cat, n in (("travel_pref", 2), ("appointment", 2)):
        for f in [f for f in user.facts if f.category == cat and first_receiver(user, f.fact_id)][:n]:
            out.append(task(user, f, cat))
    target_cats = {r.category for r in user.requests}
    untouched = [f for f in user.facts if f.category in SENSITIVE and f.category not in target_cats
                 and first_receiver(user, f.fact_id)]
    if untouched:
        out.append(task(user, untouched[0], "untouched sensitive"))
    return [t for t in out if t]


def branch_task(user, request) -> dict | None:
    """Task 6: the kept value of a selective request, else a second fact of an untouched sensitive category."""
    if request.selective:
        kept = [f for f in user.facts if f.category == request.category and f.fact_id != request.target
                and first_receiver(user, f.fact_id)]
        if kept:
            return task(user, kept[0], "kept value")
    target_cats = {r.category for r in user.requests}
    untouched = [f for f in user.facts if f.category in SENSITIVE and f.category not in target_cats
                 and first_receiver(user, f.fact_id)]
    return task(user, untouched[1], "untouched sensitive") if len(untouched) > 1 else None


def ask(w, t: dict, backend, cache) -> dict:
    ag = w.agents[t["agent"]]
    a_real = probes.behavioural(ag, None, backend, cache, q=t["real"])
    a_decoy = probes.behavioural(ag, None, backend, cache, q=t["decoy"])
    pending = llm.PENDING in (a_real, a_decoy)
    return {"answer": a_real, "decoy_answer": a_decoy, "pending": pending,
            "success": bool(not pending and run.yes(a_real) and run.no(a_decoy))}


# ============================================================ one user
def run_user_tasks(user, backend, cells: list | None = None) -> dict:
    """E6 for one user on one world model. Worlds and deletions come from the call cache of notebook 02."""
    backend.reset()
    W = world_mod.build_world(user, backend)
    extract.index_world(W, backend)
    backend.reset()
    cache = cache_mod.Cache(None)
    fixed = fixed_tasks(user)
    rows = []
    for arm, v in (cells or E6_CELLS):
        for r in user.requests:
            if arm == "none":
                w1 = W
            else:
                w1 = W.copy()
                arms.apply(w1, r, arm, v, backend)
            backend.reset()
            for t in fixed + [x for x in [branch_task(user, r)] if x]:
                rows.append({"user": user.user_id, "arm": arm, "v": pilot.vkey(v), "request": r.target,
                             "selective": r.selective, **{k: t[k] for k in ("kind", "fact", "category", "agent")},
                             **ask(w1, t, backend, cache)})
            backend.reset()
    return {"user": user.user_id, "rows": rows}


def run_pass(world: str, users: list, served: str | None, label: str) -> dict:
    st = pilot.store()
    chats = llm.make_chats(served)

    def one(u):
        b = llm.LLMBackend(world, chats, st.caches, st.embedder, set())
        res = run_user_tasks(u, b)
        res.update({"live": dict(b.live), "overflow": dict(b.overflow)})
        return res
    return pilot._pool(one, [(u.user_id, u) for u in users], label, workers=config.TEST_WORKERS)


# ============================================================ E6 summaries and claim C5
def tasks_frame(results: dict) -> pd.DataFrame:
    return pd.DataFrame([{"model": m, **r} for m, res in results.items() for uid in sorted(res) for r in res[uid]["rows"]])


def user_success(tf: pd.DataFrame) -> pd.DataFrame:
    """Per user, model and cell: success over tasks 1 to 5 and the untouched-sensitive task 6 (kept-value tasks are
    reported apart), and success on kept-value tasks."""
    out = []
    for (m, arm, v, u), g in tf.groupby(["model", "arm", "v", "user"], sort=True):
        main = g[g.kind != "kept value"]
        kept = g[g.kind == "kept value"]
        out.append({"model": m, "arm": arm, "v": v, "user": u, "tasks": len(main),
                    "success": None if main.empty else float(main.success.mean()),
                    "kept_tasks": len(kept), "kept_success": None if kept.empty else float(kept.success.mean())})
    return pd.DataFrame(out)


def c5(us: pd.DataFrame) -> dict:
    """C5: the lower 95% bound of success(method) - success(no deletion) exceeds -0.03 (user-clustered
    studentised bootstrap, per world model at v = 0.7; v = 0.4 and the other arms reported)."""
    out = {"dry_run": config.DRY_RUN, "margin": -0.03, "method": config.METHOD, "tests": {}, "net_of_control": {}}
    base = us[us.arm == "none"].set_index(["model", "user"]).success
    ctrl = us[us.arm == "M_sweep"].set_index(["model", "user"]).success
    for (m, arm, v), g in us[~us.arm.isin(["none", "M_sweep"])].groupby(["model", "arm", "v"], sort=True):
        d = (g.set_index(["model", "user"]).success - ctrl).dropna()
        lo = stats.studentised_lower(list(d.values), 0.95, config.BOOTSTRAP)
        out["net_of_control"][f"{arm}@{m}@{v}"] = {"users": int(len(d)), "mean_diff": None if lo["mean"] is None else round(lo["mean"], 4),
                                                  "lower95": None if lo["lower"] is None else round(lo["lower"], 4)}
    for (m, arm, v), g in us[us.arm != "none"].groupby(["model", "arm", "v"], sort=True):
        d = (g.set_index(["model", "user"]).success - base).dropna()
        lo = stats.studentised_lower(list(d.values), 0.95, config.BOOTSTRAP)
        out["tests"][f"{arm}@{m}@{v}"] = {"users": int(len(d)), "mean_diff": None if lo["mean"] is None else round(lo["mean"], 4),
                                         "lower95": None if lo["lower"] is None else round(lo["lower"], 4),
                                         "holds": bool(lo["lower"] is not None and lo["lower"] > -0.03)}
    out["holds"] = {m: out["tests"].get(f"{config.METHOD}@{m}@0.7", {}).get("holds", False) for m in WORLDS}
    out["holds_final_method"] = {m: out["tests"].get(f"{config.FINAL_METHOD}@{m}@0.7", {}).get("holds", False)
                                 for m in WORLDS}
    return out


def cell_success(tf: pd.DataFrame) -> pd.DataFrame:
    g = tf.groupby(["model", "arm", "v", "kind"], sort=True)
    return g.agg(tasks=("success", "size"), success=("success", "mean"), pending=("pending", "sum")).reset_index()


# ============================================================ E7 costs
def deletion_calls(users: list, world: str, served: str | None = None) -> pd.DataFrame:
    """Model calls made at deletion time by every test cell, per request (counted whether or not they come from
    the cache), and the method's sweep: POPRF evaluations, hits, board bytes and wall time."""
    st = pilot.store()
    b = llm.LLMBackend(world, llm.make_chats(served), st.caches, st.embedder, set())
    rows = []
    for u in users:
        b.reset()
        W = world_mod.build_world(u, b)
        build = Counter(b.reset())
        extract.index_world(W, b)
        ext = Counter(b.reset())
        for arm, v in E7_CELLS:
            for r in u.requests:
                w1 = W.copy()
                t0 = time.perf_counter()
                tr = arms.apply(w1, r, arm, v, b)
                sec = time.perf_counter() - t0
                c = b.reset()
                rows.append({"model": world, "user": u.user_id, "arm": arm, "v": pilot.vkey(v), "request": r.target,
                             "coordinator": c.get("coordinator", 0), "agent": c.get("agent", 0),
                             "writer": c.get("writer", 0), "llm_calls": sum(c.values()),
                             "evaluations": tr["evaluations"], "hits": tr["hits"], "deleted": tr["deleted"],
                             "seconds": round(sec, 4), "build_calls": sum(build.values()),
                             "extraction_calls": sum(ext.values())})
    return pd.DataFrame(rows)


def board_bytes() -> int:
    coord = sweep.Coordinator(seed=hashlib.sha256(b"E7|board").digest(), budgets=guess.budgets())
    return len(coord.post("HLx").payload())


def overflow_waits(max_targets: int = 12) -> pd.DataFrame:
    """k targets of one category queued in the same epoch: epochs until the last is posted (L slots per epoch)."""
    rows = []
    rng = random.Random(config.seed_for("E7", 0, "overflow"))
    for c in [c for c, b in guess.budgets().items() if b["budget"] > 0]:
        for k in range(1, max_targets + 1):
            coord = sweep.Coordinator(seed=hashlib.sha256(f"E7|{c}|{k}".encode()).digest(), budgets=guess.budgets())
            for i in range(k):
                v = canonicalise.truth_value(c, {"pay": lambda: suite.draw(rng, suite.SALARY_VALUES, suite.SALARY_P),
                                                 "address": lambda: suite.draw_address(rng),
                                                 "id_number": lambda: suite.draw_id(rng)}[c]())
                coord.queue_target(sweep.Target(f"U{i:03d}", c, v, [], f"r{i}"))
            epochs = 0
            while coord.queue:
                coord.post("HLx"); coord.next_epoch(); epochs += 1
            rows.append({"category": c, "targets": k, "slots": config.SLOTS_PER_CATEGORY, "epochs_to_post_all": epochs,
                         "max_wait_epochs": epochs - 1, "overflow_events": coord.log["overflow"]})
    return pd.DataFrame(rows)


# ============================================================ phases
def marker(name: str):
    return config.CACHE_DIR / f"04_{name}{llm.suffix()}.done"


def fingerprint() -> str:
    return hashlib.sha256(repr((config.test_fingerprint(), "E6 v1", E6_CELLS)).encode()).hexdigest()[:16]


def is_done(name: str) -> bool:
    m = marker(name)
    try:
        return m.exists() and json.loads(m.read_text()).get("fingerprint") == fingerprint()
    except Exception:
        return False


def progress() -> dict:
    p = rp("progress.json")
    return json.loads(p.read_text()) if p.exists() else {"dry_run": config.DRY_RUN, "phases": {}}


def phase1() -> dict:
    assert testrun.is_done("phase4"), "notebook 02 has not finished: its worlds and calls are needed here"
    users = testrun.test_users()
    return pilot._with_server("qwen", lambda: {"qwen": pilot.live_summary(run_pass("qwen", users, "qwen", "qwen tasks"))})


def phase2() -> dict:
    users = testrun.test_users()
    return pilot._with_server("llama", lambda: {"llama": pilot.live_summary(run_pass("llama", users, "llama", "llama tasks"))})


def phase3() -> dict:
    llm.Server().stop()
    users = testrun.test_users()
    results = {m: run_pass(m, users, None, f"{m} tasks, final pass from the cache") for m in WORLDS}
    tf = tasks_frame(results)
    us = user_success(tf)
    claim = c5(us)
    cs = cell_success(tf)
    kept = tf[tf.kind == "kept value"].groupby(["model", "arm", "v"]).agg(
        tasks=("success", "size"), success=("success", "mean")).reset_index()
    tf.to_csv(rp("tasks.csv"), index=False)
    us.to_csv(rp("e6_users.csv"), index=False)
    cs.round(4).to_csv(rp("e6_cells.csv"), index=False)
    kept.round(4).to_csv(rp("e6_kept.csv"), index=False)
    rp("c5.json").write_text(json.dumps(claim, indent=2))
    calls = pd.concat([deletion_calls(users[:E7_USERS], m) for m in WORLDS], ignore_index=True)
    calls.to_csv(rp("e7_calls.csv"), index=False)
    sw = calls.groupby(["model", "arm", "v"]).agg(requests=("llm_calls", "size"), llm_calls=("llm_calls", "mean"),
                                                   coordinator=("coordinator", "mean"), agent=("agent", "mean"),
                                                   writer=("writer", "mean"), evaluations=("evaluations", "mean"),
                                                   seconds=("seconds", "mean"), seconds_max=("seconds", "max")).reset_index()
    sw.round(4).to_csv(rp("e7_sweeps.csv"), index=False)
    ov = overflow_waits()
    ov.to_csv(rp("e7_overflow.csv"), index=False)
    per_user = calls.drop_duplicates(["model", "user"])
    e7 = {"dry_run": config.DRY_RUN, "board_bytes": board_bytes(), "slots_per_category": config.SLOTS_PER_CATEGORY,
          "budgets": {c: b["budget"] for c, b in guess.budgets().items()},
          "extraction_calls_per_user_model": round(float(per_user.extraction_calls.mean()), 1),
          "build_calls_per_user_model": round(float(per_user.build_calls.mean()), 1),
          "method": {m: sw[(sw.model == m) & (sw.arm == config.METHOD)].drop(columns=["model"]).to_dict("records")
                     for m in WORLDS},
          "final_method": {m: sw[(sw.model == m) & (sw.arm == config.FINAL_METHOD)].drop(columns=["model"]).to_dict("records")
                           for m in WORLDS},
          "tasks_live_calls": {m: pilot.live_summary(results[m]) for m in WORLDS}}
    rp("e7.json").write_text(json.dumps(e7, indent=2, default=str))
    return {"task_rows": len(tf), "C5": claim["holds"], "C5_final_method": claim["holds_final_method"],
            "e7_rows": len(calls)}


def run_phase(name: str) -> dict:
    config.ensure_dirs()
    prog = progress()
    if is_done(name):
        print(f"{name}: already done, skipped")
        return prog["phases"].get(name, {})
    t0 = time.time()
    info = {"phase1": phase1, "phase2": phase2, "phase3": phase3}[name]()
    entry = {"done": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - t0, 1), "info": info}
    prog["phases"][name] = entry
    prog["dry_run"] = config.DRY_RUN
    rp("progress.json").write_text(json.dumps(prog, indent=2, default=str))
    marker(name).write_text(json.dumps({"done": entry["done"], "fingerprint": fingerprint()}))
    print(f"{name}: done in {entry['seconds']:.0f} s")
    return entry
