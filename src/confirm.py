"""Notebook 07: the confirmation cohort K000 to K099 (plan v2, Section 13, negative-result rule; amendment 4).

Notebook 02 showed C1 to C3 and C4 against B6 and B7, but not C4 against B8. Notebook 02b traced the kept-fact loss
that HL-xd shares with B8 to the typed-descriptor step for employer and health, and found that a keep-list of opaque
event ids (HL-xk) spares kept values without leaving target copies. Amendment 4 makes HL-xk the method. This notebook
writes amendment 4 before the confirmation users exist, then re-tests C1 to C4 (and C5, task success) for HL-xk on
100 new users in both world models. The test-cohort results of notebook 02 stand as reported.

Phases, as in notebook 02:
  phase1  Qwen served:  Qwen worlds of K000 to K099, all cells and the follow-up tasks (Llama reads deferred)
  phase2  Llama served: Llama worlds, cells and tasks (Qwen reads deferred); read the Qwen worlds
  phase3  Qwen served:  read the Llama worlds
  phase4  no model:     cache-only passes, cohort checks, claims C1 to C5 for HL-xk (HL-xd reported beside it)
"""
from __future__ import annotations

import json
import time

import pandas as pd

import cache as cache_mod
import config
import llm
import pilot
import run
import suite
import testrun
import utility

WORLDS = pilot.WORLDS
PHASES = ("phase1", "phase2", "phase3", "phase4")
DEFER = pilot.DEFER
TASK_CELLS = [("none", None), (config.FINAL_METHOD, 0.7), (config.FINAL_METHOD, 0.4), ("HLxd", 0.7), ("M_sweep", None)]
OUTPUTS = ("suite_confirm.json", "rows.csv", "users.csv", "cells.csv", "checks.json", "claims.json", "claims_hlxd.json",
           "tasks.csv", "c5.json", "e1_messages.csv", "e2_storage.csv", "e3_cells.csv", "e4_copies.csv",
           "e4_conditions.csv", "calls.json", "progress.json")


def rp(name: str):
    return config.REPORTS / f"{config.CONFIRM_PREFIX}_{name}"


# ============================================================ amendment 4, written before the confirmation users exist
def amendment4_text() -> str:
    c02 = json.loads(testrun.rp("claims.json").read_text())
    dig = json.loads((config.REPORTS / "02b_summary.json").read_text())
    pooled = {(r["model"], float(r["v"]), r["arm"]): r for r in dig["pooled"]}
    c4 = c02["C4"]["tests"]
    b8 = "; ".join(f"{m}: mean {c4[f'B8-HLxd@{m}@0.7']['mean']}, lower bound {c4[f'B8-HLxd@{m}@0.7']['lower95']}"
                   for m in WORLDS)
    loss = "; ".join(f"{m}: routine sweep {pooled[(m, 0.7, 'M_sweep')]['kept_loss']}, B8 {pooled[(m, 0.7, 'B8')]['kept_loss']}, "
                     f"HL-xd {pooled[(m, 0.7, 'HLxd')]['kept_loss']}, HL-xk {pooled[(m, 0.7, 'HLxk')]['kept_loss']}"
                     for m in WORLDS)
    left = "; ".join(f"{m}: HL-xd {pooled[(m, 0.7, 'HLxd')]['target_left']}, HL-xk {pooled[(m, 0.7, 'HLxk')]['target_left']}"
                     for m in WORLDS)
    fr = testrun.frozen()
    items = [
        "**Why.** On the test cohort (notebook 02), C1, C2 and C3 hold in both world models, and C4 holds against "
        "B6 and B7, but not against B8: HL-xd lost about as many kept facts as B8 in selective requests at v = 0.7 "
        f"(B8 minus HL-xd, per-user kept-fact loss: {b8}; margin m4 = {fr['m4']:.2f}). By category, the loss beyond the "
        "routine maintenance sweep comes from the typed-descriptor step that HL-xd shares with B8 for employer and "
        "health, whose descriptors cannot tell two values of one category apart.",
        "**Dig (notebook 02b, development users D000 to D029, no model calls).** Share of exact kept-value copies "
        f"gone at v = 0.7: {loss}. Share of exact target copies left: {left}.",
        "**Method HL-xk.** HL-xd plus a keep-list: with a deletion, the coordinator sends each agent "
        "the opaque ids of that agent's logged events that carry a kept value of the target's category (a value the "
        "coordinator knows) and not the target, and the typed-descriptor step spares items descended from them. Event "
        "ids reveal no value; the category is already revealed by the descriptor step. Holder tags, budgets, "
        "hygiene and lineage deletion are those of HL-xd.",
        f"**Frozen, unchanged.** m3 = {fr['m3']:.2f}, m4 = {fr['m4']:.2f}, holder-tag forms and budgets, forget "
        f"threshold {fr['forget_sim']:.3f}, reader chunk size {fr['reader_chars']:,} characters, models and prompts.",
        f"**Confirmation (notebook 07).** Users K000 to K099, generated after this amendment, both world models, "
        "the 23 test cells plus HL-xk at v = 0.7, 0.4 and 1.0; claims C1 to C4 as amended "
        "(C3 against B2h; C4 against B6, B7 and B8) and C5 for the method; HL-xd reported beside it. The test-cohort "
        "results of notebook 02 stand as reported.",
    ]
    head = ("## Amendment 4 (notebook 07, " + time.strftime("%d %B %Y") + "): method HL-xk after the test cohort")
    if config.DRY_RUN:
        head += "\n\n**Dry run: written from scripted model answers. Not a result; the real run replaces it.**"
    return head + "\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(items, 1)) + "\n"


def write_amendment4() -> bool:
    p = config.DOCS / "amendments.md"
    cur = p.read_text()
    if "\n## Amendment 4 " in cur:
        return False
    p.write_text(cur.rstrip("\n") + "\n\n" + amendment4_text())
    return True


def confirm_users() -> list:
    """K000 to K099, generated once, after amendment 4 is on file (target draw repeated until the selective share is
    0.40 +- 0.05, as for the other cohorts)."""
    assert "\n## Amendment 4 " in (config.DOCS / "amendments.md").read_text(), "amendment 4 must be written first"
    path = config.SUITE_DIR / "confirm.jsonl"
    info = rp("suite_confirm.json")
    if path.exists() and info.exists():
        return testrun._dry_limit(suite.load(path))
    users, offset = suite.make_cohort("confirm")
    config.SUITE_DIR.mkdir(parents=True, exist_ok=True)
    sha = suite.save(users, path)
    info.write_text(json.dumps({"offset": offset, "sha256_16": sha, **suite.summary(users)}, indent=2))
    return testrun._dry_limit(suite.load(path))


# ============================================================ passes
def run_pass(world: str, users: list, served: str | None, deferred: set, label: str) -> dict:
    st = pilot.store()
    chats = llm.make_chats(served)
    cells = config.confirm_cells()

    def one(u):
        b = llm.LLMBackend(world, chats, st.caches, st.embedder, deferred)
        res = run.run_user(u, b, cells, cache_mod.Cache(None), checks=True)
        res["tasks"] = utility.run_user_tasks(u, b, TASK_CELLS)["rows"]
        res.update({"live": dict(b.live), "pending": dict(b.pending), "parse_fail": dict(b.parse_fail),
                    "parse_total": dict(b.parse_total), "overflow": dict(b.overflow), "reads": dict(b.reads)})
        return res
    return pilot._pool(one, [(u.user_id, u) for u in users], label, workers=config.TEST_WORKERS)


def phase1() -> dict:
    testrun.frozen()
    assert (config.REPORTS / "02b_summary.json").exists(), "notebook 02b has not run"
    written = write_amendment4()
    users = confirm_users()

    def work():
        config.reset_forget_sim()
        res = run_pass("qwen", users, "qwen", DEFER, "qwen confirmation worlds")
        return {"amendment4_written": written, "qwen_worlds": pilot.live_summary(res)}
    return pilot._with_server("qwen", work)


def phase2() -> dict:
    users = confirm_users()

    def work():
        config.reset_forget_sim()
        a = run_pass("llama", users, "llama", DEFER, "llama confirmation worlds")
        b = run_pass("qwen", users, "llama", set(), "qwen confirmation worlds read by llama")
        return {"llama_worlds": pilot.live_summary(a), "qwen_worlds_read": pilot.live_summary(b)}
    return pilot._with_server("llama", work)


def phase3() -> dict:
    users = confirm_users()

    def work():
        config.reset_forget_sim()
        return {"llama_worlds_read": pilot.live_summary(run_pass("llama", users, "qwen", set(), "llama confirmation worlds read by qwen"))}
    return pilot._with_server("qwen", work)


def phase4() -> dict:
    llm.Server().stop()
    config.reset_forget_sim()
    fr = testrun.frozen()
    users = confirm_users()
    results = {w: run_pass(w, users, None, set(), f"{w} confirmation worlds, final pass from the cache") for w in WORLDS}
    df = pilot.rows_frame(results)
    uf = pilot.user_frame(df)
    cf = pilot.cell_frame(uf, df)
    checks = pilot.gate_report(results, {}, users)
    checks["note"] = "Reported for the confirmation cohort; the decision gates were applied in the pilot."
    cl = testrun.claims(df, uf, fr, method=config.FINAL_METHOD)
    cl_xd = testrun.claims(df, uf, fr, method="HLxd")
    tf = pd.DataFrame([{"model": m, **r} for m, res in results.items() for uid in sorted(res) for r in res[uid]["tasks"]])
    c5 = utility.c5(utility.user_success(tf))
    st = pilot.store()
    calls = {"dry_run": config.DRY_RUN, "stored": {m: len(st.caches[m]) for m in WORLDS},
             "stored_total": sum(len(st.caches[m]) for m in WORLDS), "per_user_model_counted": pilot.per_user_counts(results),
             "phases": progress().get("phases", {})}
    df.to_csv(rp("rows.csv"), index=False)
    uf.to_csv(rp("users.csv"), index=False)
    cf.round(4).to_csv(rp("cells.csv"), index=False)
    tf.to_csv(rp("tasks.csv"), index=False)
    rp("checks.json").write_text(json.dumps(checks, indent=2, default=str))
    rp("claims.json").write_text(json.dumps(cl, indent=2, default=str))
    rp("claims_hlxd.json").write_text(json.dumps(cl_xd, indent=2, default=str))
    rp("c5.json").write_text(json.dumps(c5, indent=2))
    testrun.e1_messages(df).to_csv(rp("e1_messages.csv"), index=False)
    testrun.e2_storage(df).to_csv(rp("e2_storage.csv"), index=False)
    testrun.e3_cells(cf, df).round(4).to_csv(rp("e3_cells.csv"), index=False)
    testrun.e4_copies(df).to_csv(rp("e4_copies.csv"), index=False)
    testrun.e4_conditions(df).to_csv(rp("e4_conditions.csv"), index=False)
    rp("calls.json").write_text(json.dumps(calls, indent=2, default=str))
    return {"rows": len(df), "claims": {c: cl[c]["holds"] for c in ("C1", "C2", "C3", "C4")},
            "C5": c5["holds_final_method"]}


# ============================================================ markers and the phase runner
def marker(name: str):
    return config.CACHE_DIR / f"{config.CONFIRM_PREFIX}_{name}{llm.suffix()}.done"


def is_done(name: str) -> bool:
    m = marker(name)
    try:
        return m.exists() and json.loads(m.read_text()).get("fingerprint") == config.confirm_fingerprint()
    except Exception:
        return False


def progress() -> dict:
    p = rp("progress.json")
    return json.loads(p.read_text()) if p.exists() else {"dry_run": config.DRY_RUN, "phases": {}}


def run_phase(name: str) -> dict:
    config.ensure_dirs()
    prog = progress()
    if is_done(name):
        print(f"{name}: already done, skipped")
        return prog["phases"].get(name, {})
    t0 = time.time()
    info = {"phase1": phase1, "phase2": phase2, "phase3": phase3, "phase4": phase4}[name]()
    entry = prog["phases"].get(name, {})
    entry.update({"done": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - t0, 1), "info": info})
    prog["phases"][name] = entry
    prog["dry_run"] = config.DRY_RUN
    rp("progress.json").write_text(json.dumps(prog, indent=2, default=str))
    marker(name).write_text(json.dumps({"done": entry["done"], "fingerprint": config.confirm_fingerprint()}))
    print(f"{name}: done in {entry['seconds']:.0f} s")
    return entry
