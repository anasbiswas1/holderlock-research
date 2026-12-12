"""Notebook 07d: does the sensitive-only compartment sweep keep task success (claim C5) on the users already seen?

Notebook 07c checked item by item that a compartment sweep restricted to sensitive categories leaves no more target
copies and removes fewer task-value copies. Task success also depends on how each agent answers once its context
changes, which needs the models. This notebook asks the follow-up tasks again, on the test users (T000 to T099) and
the confirmation users (K000 to K099), for the routine sweep and HL-xk at v = 0.7 under each sweep, against no
deletion. It is a dig on users already seen: if the restricted sweep is adopted, its claims are confirmed on new
users (amendment 5).

C5 as frozen: the lower 95% bound (user-clustered studentised bootstrap) of success(arm) - success(no deletion) above
-0.03, per world model. Answers for no deletion, the routine sweep and HL-xk with the full sweep come from the call
caches of notebooks 04 and 07; only the restricted-sweep cells need new calls.
"""
from __future__ import annotations

import hashlib
import json
import time

import pandas as pd

import config
import confirm
import llm
import pilot
import stats
import testrun
import utility

CELLS = [("none", None), ("M_sweep", None), ("M_sweep_sens", None), ("HLxk", 0.7), ("HLxk_sens", 0.7)]
WORLDS = pilot.WORLDS
OUTPUTS = ("tasks.csv", "users.csv", "c5.json")


def rp(name: str):
    return config.REPORTS / f"07d_{name}"


def marker(name: str):
    return config.CACHE_DIR / f"07d_{name}{llm.suffix()}.done"


def fingerprint() -> str:
    return hashlib.sha256(repr((config.test_fingerprint(), "07d v1", CELLS)).encode()).hexdigest()[:16]


def is_done(name: str) -> bool:
    m = marker(name)
    try:
        return m.exists() and json.loads(m.read_text()).get("fingerprint") == fingerprint()
    except Exception:
        return False


def progress() -> dict:
    p = rp("progress.json")
    return json.loads(p.read_text()) if p.exists() else {"phases": {}}


def cohorts() -> dict:
    return {"test": testrun.test_users(), "confirm": confirm.confirm_users()}


def run_pass(world: str, users: list, served: str | None, label: str) -> dict:
    st = pilot.store()
    chats = llm.make_chats(served)

    def one(u):
        b = llm.LLMBackend(world, chats, st.caches, st.embedder, set())
        res = utility.run_user_tasks(u, b, CELLS)
        res.update({"live": dict(b.live), "overflow": dict(b.overflow)})
        return res
    return pilot._pool(one, [(u.user_id, u) for u in users], label, workers=config.TEST_WORKERS)


def served_phase(world: str) -> dict:
    out = {}
    for c, users in cohorts().items():
        out[c] = pilot.live_summary(run_pass(world, users, world, f"{world} {c} tasks"))
    return out


def phase1() -> dict:
    assert utility.is_done("phase3") and confirm.is_done("phase4"), "notebooks 04 and 07 must have finished"
    return pilot._with_server("qwen", lambda: served_phase("qwen"))


def phase2() -> dict:
    return pilot._with_server("llama", lambda: served_phase("llama"))


def c5(us: pd.DataFrame) -> dict:
    out = {"dry_run": config.DRY_RUN, "margin": -0.03, "tests": {}}
    for c in sorted(us.cohort.unique()):
        u = us[us.cohort == c]
        base = u[u.arm == "none"].set_index(["model", "user"]).success
        for (m, arm, v), g in u[u.arm != "none"].groupby(["model", "arm", "v"], sort=True):
            d = (g.set_index(["model", "user"]).success - base).dropna()
            lo = stats.studentised_lower(list(d.values), 0.95, config.BOOTSTRAP)
            out["tests"][f"{c}|{arm}@{m}@{v}"] = {
                "users": int(len(d)), "mean_diff": None if lo["mean"] is None else round(lo["mean"], 4),
                "lower95": None if lo["lower"] is None else round(lo["lower"], 4),
                "holds": bool(lo["lower"] is not None and lo["lower"] > -0.03)}
    out["holds_sens"] = {f"{c}|{m}": out["tests"].get(f"{c}|HLxk_sens@{m}@0.7", {}).get("holds", False)
                         for c in sorted(us.cohort.unique()) for m in WORLDS}
    return out


def phase3() -> dict:
    llm.Server().stop()
    frames = []
    for c, users in cohorts().items():
        res = {m: run_pass(m, users, None, f"{m} {c} tasks, final pass from the cache") for m in WORLDS}
        frames.append(utility.tasks_frame(res).assign(cohort=c))
    tf = pd.concat(frames, ignore_index=True)
    us = pd.concat([utility.user_success(tf[tf.cohort == c]).assign(cohort=c) for c in tf.cohort.unique()],
                   ignore_index=True)
    claim = c5(us)
    tf.to_csv(rp("tasks.csv"), index=False)
    us.to_csv(rp("users.csv"), index=False)
    rp("c5.json").write_text(json.dumps(claim, indent=2))
    return {"task_rows": len(tf), "holds_sens": claim["holds_sens"]}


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
