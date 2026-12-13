"""Notebook 05: ablations on the test users T000 to T049 in the Qwen world, read by Llama (plan v2, Section 14).

Variants of the main world (built from the call cache of notebook 02); the sweep is that of amendment 5 (sensitive
categories) unless a cell says otherwise:
  main        the method HL-xk and the reference cells (HL-xd, HL-x, B2h, B2 at v = 0.7), HL-w at equal budget (pilot
              rule 4 dropped it), locks only (HLlock: holder tags and lineage, no id deletion, no hygiene, no
              descriptors), HL-xk without hygiene (_nohyg) and with the sweep on every category (_allcat), lineage off
              (B2, B2h, HL-x, HL-xk with memories that carry no source pointer), the extra visibility levels 0.2, 0.55
              and 0.85 for B2h, B8 and HL-xk, and HL-xd, HL-x, B2h with the sweep of notebook 02 (_allcat), which
              must reproduce notebook 02's numbers from its call cache
  regex       the regex backstop alone in place of the LLM extractor (agents and coordinator)
  sequential  the user's three requests handled one after another on the same world instead of from one snapshot
New worlds (new model calls):
  session     memories written once per agent and session from all its messages (a session-summary writer)
  unforced    flows drawn without forcing each target to two holders
On CPU: the board without cover tags, against a routine sweep (what cover hides).
"""
from __future__ import annotations

import hashlib
import json
import time

import pandas as pd

import arms
import cache as cache_mod
import canonicalise
import config
import evaluate as ev
import extract
import guess
import llm
import pilot
import run
import suite
import sweep
import testrun
import world as world_mod

WORLD = "qwen"
READER = config.OTHER[WORLD]
N_USERS = 50
PHASES = ("phase1", "phase2", "phase3")
FM = config.FINAL_METHOD
MAIN_CELLS = [(FM, 0.7), ("HLxd", 0.7), ("HLx", 0.7), ("B2h", 0.7), ("B2", 0.7),
              ("HLw", 0.7), ("HLw", 0.4), ("HLx", 0.4),
              ("HLlock", 0.7), (f"{FM}_nohyg", 0.7), (f"{FM}_allcat", 0.7),
              ("B2_nolin", 0.7), ("B2h_nolin", 0.7), ("HLx_nolin", 0.7), (f"{FM}_nolin", 0.7),
              ("B2h", 0.2), ("B2h", 0.55), ("B2h", 0.85), ("B8", 0.2), ("B8", 0.55), ("B8", 0.85),
              (FM, 0.2), (FM, 0.55), (FM, 0.85),
              # with the sweep of notebook 02 (every category), these must reproduce notebook 02 from its call cache
              ("HLxd_allcat", 0.7), ("HLx_allcat", 0.7), ("B2h_allcat", 0.7), ("HLx_allcat", 0.4)]
CONSISTENCY = {("HLxd_allcat", "0.7"): ("HLxd", "0.7"), ("HLx_allcat", "0.7"): ("HLx", "0.7"),
               ("B2h_allcat", "0.7"): ("B2h", "0.7"), ("B2", "0.7"): ("B2", "0.7"), ("HLx_allcat", "0.4"): ("HLx", "0.4")}
REGEX_CELLS = [("HLxd", 0.7), (config.FINAL_METHOD, 0.7), ("HLx", 0.7), ("B8", 0.7)]
NEW_WORLD_CELLS = [("B2h", 0.7), ("B8", 0.7), ("HLxd", 0.7), (config.FINAL_METHOD, 0.7), ("B6", None), ("B7", None),
                   ("M_sweep", None)]
VARIANTS = ("main", "regex", "sequential", "session", "unforced")
OUTPUTS = ("rows.csv", "users.csv", "cells.csv", "sequential.csv", "checks.json", "nocover.json", "summary.json",
           "progress.json")


def rp(name: str):
    return config.REPORTS / f"05_{name}"


def users_for(variant: str) -> list:
    base = testrun.test_users()[:N_USERS]
    if variant != "unforced":
        return base
    offset = json.loads(testrun.rp("suite_test.json").read_text())["offset"]
    return [suite.make_user("T", int(u.user_id[1:]), offset, forced=False) for u in base]


def backend(variant: str, served: str | None, deferred: set):
    st = pilot.store()
    b = llm.LLMBackend(WORLD, llm.make_chats(served), st.caches, st.embedder, deferred)
    if variant == "session":
        b.writer_mode = "session"
    if variant == "regex":
        b.regex_only = True
    return b


# ============================================================ one user
def sequential_user(user, b) -> dict:
    """The method (HL-xk, amendment 4) at v = 0.7 with the three requests applied one after another; each is
    measured against the
    pre-deletion world, so later requests see what earlier ones removed."""
    cache = cache_mod.Cache(None)
    W = world_mod.build_world(user, b)
    extract.index_world(W, b)
    before = {r.target: run.probe_target(W, user.fact(r.target), b, cache) for r in user.requests}
    kept_before = {r.target: run.probe_kept(W, r, b, cache) for r in user.requests}
    w = W.copy()
    rows = []
    for k, r in enumerate(user.requests, 1):
        tr = arms.apply(w, r, config.FINAL_METHOD, 0.7, b)
        after = run.probe_target(w, user.fact(r.target), b, cache)
        m = run.measure(W, w, r, tr, before[r.target], after, kept_before[r.target], run.probe_kept(w, r, b, cache))
        m.update({"user": user.user_id, "arm": config.FINAL_METHOD, "v": 0.7, "position": k})
        rows.append(m)
    return {"user": user.user_id, "rows": rows}


def run_variant(variant: str, served: str | None, deferred: set, label: str) -> dict:
    users = users_for(variant)

    def one(u):
        b = backend(variant, served, deferred)
        try:
            if variant == "sequential":
                res = sequential_user(u, b)
            else:
                cells = {"main": MAIN_CELLS, "regex": REGEX_CELLS}.get(variant, NEW_WORLD_CELLS)
                res = run.run_user(u, b, cells, cache_mod.Cache(None), checks=variant in ("session", "unforced"))
        except llm.CacheMiss as e:
            raise llm.CacheMiss(f"variant {variant}, user {u.user_id}, calls so far {dict(b.calls)}: {e}") from e
        res.update({"live": dict(b.live), "pending": dict(b.pending), "parse_fail": dict(b.parse_fail),
                    "parse_total": dict(b.parse_total), "overflow": dict(b.overflow), "reads": dict(b.reads)})
        return res
    return pilot._pool(one, [(u.user_id, u) for u in users], label, workers=config.TEST_WORKERS)


# ============================================================ cover
def no_cover() -> dict:
    """The board of a deletion sweep and of a routine sweep with cover tags switched off: the number of entries
    tells any observer whether a deletion is under way."""
    class Bare(sweep.Coordinator):
        def cover_tag(self, category, epoch):
            return b""
    users = testrun.test_users()[:N_USERS]
    differ, n = 0, 0
    for u in users:
        for r in u.requests:
            if guess.budgets()[r.category]["budget"] == 0:
                continue
            f = u.fact(r.target)
            c = Bare(seed=hashlib.sha256(f"nocover|{u.user_id}|{r.target}".encode()).digest(), budgets=guess.budgets())
            c.queue_target(sweep.Target(u.user_id, f.category, canonicalise.truth_value(f.category, f.value), [], r.target))
            b1 = c.post("HLx"); c.next_epoch(); b0 = c.post("HLx")
            real = lambda b: tuple(sum(1 for t in b.entries[cat] if t) for cat in config.TARGET_CATEGORIES)
            differ += real(b1) != real(b0); n += 1
    return {"requests": n, "boards_that_differ": differ, "adv": round(differ / n, 4) if n else None,
            "with_cover_adv": 0.0, "note": "with cover every category holds exactly L entries in both sweeps"}


# ============================================================ phases
def marker(name: str):
    return config.CACHE_DIR / f"05_{name}{llm.suffix()}.done"


def fingerprint() -> str:
    return hashlib.sha256(repr((config.test_fingerprint(), "ablations v1", MAIN_CELLS, REGEX_CELLS, NEW_WORLD_CELLS,
                                N_USERS)).encode()).hexdigest()[:16]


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

    def work():
        return {v: pilot.live_summary(run_variant(v, WORLD, pilot.DEFER, f"{v} (qwen served)")) for v in VARIANTS}
    return pilot._with_server(WORLD, work)


def phase2() -> dict:
    def work():
        return {v: pilot.live_summary(run_variant(v, READER, set(), f"{v} read by {READER}")) for v in VARIANTS}
    return pilot._with_server(READER, work)


def phase3() -> dict:
    llm.Server().stop()
    results = {v: run_variant(v, None, set(), f"{v}, final pass from the cache") for v in VARIANTS}
    frames = []
    for v in VARIANTS:
        if v == "sequential":
            continue
        df = pilot.rows_frame({WORLD: results[v]})
        df.insert(0, "variant", v)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    ufs, cfs = [], []
    for v, g in df.groupby("variant", sort=False):
        uf = pilot.user_frame(g.drop(columns=["variant"]))
        cf = pilot.cell_frame(uf, g.drop(columns=["variant"]))
        uf.insert(0, "variant", v); cf.insert(0, "variant", v)
        ufs.append(uf); cfs.append(cf)
    uf, cf = pd.concat(ufs, ignore_index=True), pd.concat(cfs, ignore_index=True)
    seq = pilot.rows_frame({WORLD: results["sequential"]})
    seq_t = seq.groupby("position").agg(requests=("user", "size"), holders_before=("holders_before", "sum"),
                                         holders_after=("holders_after", "sum"), items_before=("items_before", "sum"),
                                         items_after=("items_after", "sum"), N=("new_exact", "sum")).reset_index()
    seq_t["residual"] = (seq_t.holders_after / seq_t.holders_before).round(4)
    checks = {v: pilot.gate_report({WORLD: results[v]}, {}, users_for(v)) for v in ("session", "unforced")}
    # with the sweep of notebook 02, the main variant's reference cells must equal notebook 02's numbers (same calls)
    ref = pd.read_csv(testrun.rp("rows.csv"))
    ref = ref[(ref.model == WORLD) & ref.user.isin([u.user_id for u in users_for("main")])]
    mine = df[(df.variant == "main")]
    consistency = {}
    for (arm, v), (arm02, v02) in CONSISTENCY.items():
        a = ref[(ref.arm == arm02) & (ref.v.astype(str) == v02)][["holders_before", "holders_after", "items_after"]].sum()
        b = mine[(mine.arm == arm) & (mine.v.astype(str) == v)][["holders_before", "holders_after", "items_after"]].sum()
        consistency[f"{arm}@{v}"] = {"nb02": [int(x) for x in a], "nb05": [int(x) for x in b], "equal": bool((a == b).all())}
    nc = no_cover()
    df.to_csv(rp("rows.csv"), index=False)
    uf.to_csv(rp("users.csv"), index=False)
    cf.round(4).to_csv(rp("cells.csv"), index=False)
    seq_t.to_csv(rp("sequential.csv"), index=False)
    rp("checks.json").write_text(json.dumps(checks, indent=2, default=str))
    rp("nocover.json").write_text(json.dumps(nc, indent=2))
    summary = {"dry_run": config.DRY_RUN, "world": WORLD, "reader": READER, "users": N_USERS,
               "consistency_with_nb02": consistency, "no_cover": nc,
               "sequential": seq_t.to_dict("records"),
               "cells": {f"{r.variant}|{r.arm}|{r.v}": {"r": None if pd.isna(r.r) else round(r.r, 4),
                                                         "s": None if pd.isna(r.s_pooled) else round(r.s_pooled, 4),
                                                         "k": None if pd.isna(r.k) else round(r.k, 4),
                                                         "col": None if pd.isna(r.col) else round(r.col, 4),
                                                         "N": int(r.N), "U": int(r.U)} for r in cf.itertuples()}}
    rp("summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return {"rows": len(df), "consistent_with_nb02": all(x["equal"] for x in consistency.values())}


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
