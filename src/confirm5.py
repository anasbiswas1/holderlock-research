"""Notebook 07e: the second confirmation cohort L000 to L099 (amendment 5).

Notebooks 04 and 07 found C5 (task success) short of its margin in the Qwen worlds, with the whole shortfall already
present under the routine compartment sweep alone. Notebook 07b traced the lost answers to false category tags: the
sweep deleted plain appointment and travel items tagged with a category outside the agent's compartment, mostly
travel preference, which is not sensitive. Notebook 07c checked item by item, on the test and confirmation users,
that a sweep restricted to sensitive categories leaves exactly as many target copies under HL-xk and removes fewer
task-value copies; notebook 07d asked the tasks again on those users. Amendment 5 restricts the sweep, in every arm
that runs it and in the maintenance control, to items tagged with a sensitive category outside the agent's
compartment. This notebook writes amendment 5 before its users exist, then re-tests C1 to C5 for HL-xk on 100 new
users in both world models, with the protocol of notebook 07. Earlier results stand as reported.

Phases, as in notebook 07:
  phase1  Qwen served:  Qwen worlds of L000 to L099, all cells and the follow-up tasks (Llama reads deferred)
  phase2  Llama served: Llama worlds, cells and tasks (Qwen reads deferred); read the Qwen worlds
  phase3  Qwen served:  read the Llama worlds
  phase4  no model:     cache-only passes, cohort checks, claims C1 to C5 for HL-xk (HL-xd reported beside it)
"""
from __future__ import annotations

import json
import time

import pandas as pd

import config
import confirm
import llm
import pilot
import suite
import testrun
import utility

WORLDS = pilot.WORLDS
PHASES = confirm.PHASES
DEFER = pilot.DEFER
OUTPUTS = confirm.OUTPUTS


def rp(name: str):
    return config.REPORTS / f"{config.CONFIRM5_PREFIX}_{name}"


# ============================================================ amendment 5, written before the users exist
def amendment5_text() -> str:
    c04 = json.loads((config.REPORTS / "04_c5.json").read_text())
    c07 = json.loads(confirm.rp("c5.json").read_text())
    s7b = json.loads((config.REPORTS / "07b_summary.json").read_text())
    s7c = json.loads((config.REPORTS / "07c_summary.json").read_text())
    s7d = json.loads((config.REPORTS / "07d_c5.json").read_text())
    m = config.FINAL_METHOD
    t = lambda c, k: f"mean {c['tests'][k]['mean_diff']}, lower bound {c['tests'][k]['lower95']}"
    why = ("**Why.** C5 (task success with the method minus no deletion, lower 95% bound above -0.03) holds in the "
           f"Llama worlds and not in the Qwen worlds: test users {t(c04, f'{m}@qwen@0.7')}; confirmation users "
           f"{t(c07, f'{m}@qwen@0.7')}. The routine compartment sweep alone gives the same shortfall (test users "
           f"{t(c04, 'M_sweep@qwen@none')}; confirmation users {t(c07, 'M_sweep@qwen@none')}); net of it, the method "
           f"changes task success by {c07['net_of_control'][f'{m}@qwen@0.7']['mean_diff']} on the confirmation users.")
    lost = s7b["tasks_lost_by_sweep"]
    dig = ("**Dig (notebook 07b, confirmation users, no model calls).** Every task-value copy the sweep removed carried "
           "an out-of-compartment category tag and no out-of-compartment value of the user: plain appointment and "
           "travel items tagged mostly as travel preferences (outside the calendar compartment), and a few tagged "
           f"with a sensitive category. Answers lost to the sweep: qwen {lost['qwen']}, llama {lost['llama']}; with every "
           f"copy removed: qwen {s7b['lost_with_all_copies_removed']['qwen']}, llama {s7b['lost_with_all_copies_removed']['llama']}.")
    tk = pd.DataFrame(s7c["tasks"]); tg = pd.DataFrame(s7c["targets"])
    def rem(c, mm, scope):
        r = tk[(tk.cohort == c) & (tk.model == mm) & (tk.arm == m) & (tk.v == "0.7") & (tk.scope == scope)].iloc[0]
        return int(r.copies_before - r.copies_after)
    def left(c, mm, scope):
        r = tg[(tg.cohort == c) & (tg.model == mm) & (tg.arm == m) & (tg.v == "0.7") & (tg.scope == scope)].iloc[0]
        return int(r.target_items_left)
    item = ("**Item level (notebook 07c, test and confirmation users, no model calls).** Restricting the sweep to "
            "sensitive categories met the decision rule fixed before the run (no more target copies or holders left "
            "under HL-xk at v = 0.7 and 0.4, and fewer task-value copies removed). Task-value copies removed under "
            "HL-xk at v = 0.7, full against restricted sweep: " + "; ".join(
                f"{c} {mm}: {rem(c, mm, 'all')} against {rem(c, mm, 'sensitive')}" for c in ("test", "confirm") for mm in WORLDS)
            + ". Exact target copies left: " + "; ".join(
                f"{c} {mm}: {left(c, mm, 'all')} against {left(c, mm, 'sensitive')}" for c in ("test", "confirm") for mm in WORLDS) + ".")
    tasks = ("**Tasks (notebook 07d, test and confirmation users).** C5 for HL-xk at v = 0.7 with the restricted sweep: "
             + "; ".join(f"{k.split('|')[0]} {k.split('@')[1]}: {t(s7d, k)}" for k in sorted(s7d["tests"])
                         if k.split("|")[1].startswith(f"{m}_sens@")) + ".")
    method = ("**Change.** The compartment sweep deletes an item only when it is tagged with a sensitive category "
              "(pay, address, identity number, employer, health) outside the agent's compartment. It applies in every "
              "arm that runs the sweep (B2h, B8, HL-x, HL-xd, HL-xk) and in the maintenance control. The method stays "
              "HL-xk; holder tags, budgets, keep-list, lineage and descriptor steps are unchanged.")
    fr = testrun.frozen()
    frozen = (f"**Frozen, unchanged.** m3 = {fr['m3']:.2f}, m4 = {fr['m4']:.2f}, holder-tag forms and budgets, forget "
              f"threshold {fr['forget_sim']:.3f}, reader chunk size {fr['reader_chars']:,} characters, models and prompts.")
    conf = ("**Confirmation (notebook 07e).** Users L000 to L099, generated after this amendment, both world models, "
            "the cells of notebook 07; claims C1 to C4 as amended (C3 against B2h; C4 against B6, B7 and B8) and C5 "
            "for HL-xk. The results of notebooks 02, 04 and 07 stand as reported.")
    head = "## Amendment 5 (notebook 07e, " + time.strftime("%d %B %Y") + "): compartment sweep on sensitive categories"
    if config.DRY_RUN:
        head += "\n\n**Dry run: written from scripted model answers. Not a result; the real run replaces it.**"
    items = [why, dig, item, tasks, method, frozen, conf]
    return head + "\n\n" + "\n".join(f"{i}. {x}" for i, x in enumerate(items, 1)) + "\n"


def write_amendment5() -> bool:
    p = config.DOCS / "amendments.md"
    cur = p.read_text()
    if "\n## Amendment 5 " in cur:
        return False
    p.write_text(cur.rstrip("\n") + "\n\n" + amendment5_text())
    return True


def confirm5_users() -> list:
    """L000 to L099, generated once, after amendment 5 is on file."""
    assert "\n## Amendment 5 " in (config.DOCS / "amendments.md").read_text(), "amendment 5 must be written first"
    path = config.SUITE_DIR / "confirm5.jsonl"
    info = rp("suite_confirm5.json")
    if path.exists() and info.exists():
        return testrun._dry_limit(suite.load(path))
    users, offset = suite.make_cohort("confirm5")
    config.SUITE_DIR.mkdir(parents=True, exist_ok=True)
    sha = suite.save(users, path)
    info.write_text(json.dumps({"offset": offset, "sha256_16": sha, **suite.summary(users)}, indent=2))
    return testrun._dry_limit(suite.load(path))


# ============================================================ phases (the protocol of notebook 07)
def phase1() -> dict:
    testrun.frozen()
    assert config.SWEEP_SCOPE == "sensitive", "amendment 5 needs config.SWEEP_SCOPE = 'sensitive'"
    for f in ("04_c5.json", "07_c5.json", "07b_summary.json", "07c_summary.json", "07d_c5.json"):
        assert (config.REPORTS / f).exists(), f"{f} is missing: notebooks 04, 07, 07b, 07c and 07d come first"
    written = write_amendment5()
    users = confirm5_users()

    def work():
        config.reset_forget_sim()
        res = confirm.run_pass("qwen", users, "qwen", DEFER, "qwen L worlds")
        return {"amendment5_written": written, "qwen_worlds": pilot.live_summary(res)}
    return pilot._with_server("qwen", work)


def phase2() -> dict:
    users = confirm5_users()

    def work():
        config.reset_forget_sim()
        a = confirm.run_pass("llama", users, "llama", DEFER, "llama L worlds")
        b = confirm.run_pass("qwen", users, "llama", set(), "qwen L worlds read by llama")
        return {"llama_worlds": pilot.live_summary(a), "qwen_worlds_read": pilot.live_summary(b)}
    return pilot._with_server("llama", work)


def phase3() -> dict:
    users = confirm5_users()

    def work():
        config.reset_forget_sim()
        return {"llama_worlds_read": pilot.live_summary(confirm.run_pass("llama", users, "qwen", set(), "llama L worlds read by qwen"))}
    return pilot._with_server("qwen", work)


def phase4() -> dict:
    llm.Server().stop()
    config.reset_forget_sim()
    fr = testrun.frozen()
    users = confirm5_users()
    results = {w: confirm.run_pass(w, users, None, set(), f"{w} L worlds, final pass from the cache") for w in WORLDS}
    df = pilot.rows_frame(results)
    uf = pilot.user_frame(df)
    cf = pilot.cell_frame(uf, df)
    checks = pilot.gate_report(results, {}, users)
    checks["note"] = "Reported for the second confirmation cohort; the decision gates were applied in the pilot."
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
    return config.CACHE_DIR / f"{config.CONFIRM5_PREFIX}_{name}{llm.suffix()}.done"


def is_done(name: str) -> bool:
    m = marker(name)
    try:
        return m.exists() and json.loads(m.read_text()).get("fingerprint") == config.confirm5_fingerprint()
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
    marker(name).write_text(json.dumps({"done": entry["done"], "fingerprint": config.confirm5_fingerprint()}))
    print(f"{name}: done in {entry['seconds']:.0f} s")
    return entry
