"""Notebook 02: the test cohort T000 to T099 with both world models (plan v2, Sections 11, 12 and 18; amendments 2
and 3). Runs only after the pilot froze the method, the margins and the forget threshold (reports/01d_rules.json).

Four phases, as in the pilot. Every model call is stored in the call cache on Drive, so a phase stopped by a
disconnect resumes where it stopped, and a finished phase leaves a marker and is skipped on a rerun.

  phase1  Qwen served:  build the Qwen worlds of the 100 test users and run the 23 cells (Llama reads deferred)
  phase2  Llama served: build and run the Llama worlds (Qwen reads deferred); read the Qwen worlds
  phase3  Qwen served:  read the Llama worlds
  phase4  no model:     cache-only passes, cohort checks, claims C1 to C4, tables for E1 to E4, reports
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

import bounds
import cache as cache_mod
import config
import llm
import pilot
import run
import stats
import suite

WORLDS = pilot.WORLDS
PHASES = ("phase1", "phase2", "phase3", "phase4")
DEFER = pilot.DEFER
V_FREE = ("B0n", "B7", "B0f", "B3", "B3d", "B6", "M_prose", "M_sweep")
PROSE = ("B0n", "B7", "B0f", "B1n", "M_prose")
OUTPUTS = ("suite_test.json", "rows.csv", "users.csv", "cells.csv", "checks.json", "claims.json", "e1_messages.csv",
           "e2_storage.csv", "e3_cells.csv", "e4_copies.csv", "e4_conditions.csv", "calls.json", "progress.json")


def rp(name: str):
    return config.REPORTS / f"{config.TEST_PREFIX}_{name}"


# ============================================================ what the pilot froze, and the test users
def frozen() -> dict:
    """The pilot's frozen choices; refuses to go on unless the pilot decided go."""
    p = config.REPORTS / f"{config.PILOT_PREFIX}_rules.json"
    assert p.exists(), f"{p.name} is missing: the pilot has not run"
    rules = json.loads(p.read_text())
    assert rules["decision"]["decision"] == "go" and rules["frozen"], (
        f"the pilot decided {rules['decision']['decision']!r}: no test users before a go")
    fr = rules["frozen"]
    assert fr["method"] == config.METHOD, (fr["method"], config.METHOD)
    assert abs(fr["forget_sim"] - config.forget_sim()) < 1e-9, (fr["forget_sim"], config.forget_sim())
    assert fr["reader_chars"] == config.READER_CHARS
    return fr


def test_users() -> list:
    """T000 to T099, generated once (the target draw repeated until the selective share is 0.40 +- 0.05) and
    stored in suite_data/test.jsonl; a later session loads the file and checks it is the same cohort."""
    path = config.SUITE_DIR / "test.jsonl"
    info = rp("suite_test.json")
    if path.exists() and info.exists():
        users = suite.load(path)
        rec = json.loads(info.read_text())
        assert len(users) == config.COHORTS["test"][1] and rec["users"] == len(users)
        return _dry_limit(users)
    users, offset = suite.make_cohort("test")
    config.SUITE_DIR.mkdir(parents=True, exist_ok=True)
    sha = suite.save(users, path)
    info.write_text(json.dumps({"offset": offset, "sha256_16": sha, **suite.summary(users)}, indent=2))
    return _dry_limit(suite.load(path))


def _dry_limit(users: list) -> list:
    """The offline check of the notebook (dry run with scripted answers) may run the first few users only."""
    n = os.environ.get("HOLDERLOCK_DRY_TEST_USERS")
    return users[:int(n)] if config.DRY_RUN and n else users


# ============================================================ markers and progress
def marker(name: str):
    return config.CACHE_DIR / f"{config.TEST_PREFIX}_{name}{llm.suffix()}.done"


def is_done(name: str) -> bool:
    m = marker(name)
    if not m.exists():
        return False
    try:
        return json.loads(m.read_text()).get("fingerprint") == config.test_fingerprint()
    except Exception:
        return False


def progress() -> dict:
    p = rp("progress.json")
    return json.loads(p.read_text()) if p.exists() else {"dry_run": config.DRY_RUN, "phases": {}}


def save_progress(d: dict) -> None:
    rp("progress.json").write_text(json.dumps(d, indent=2, default=str))


# ============================================================ passes
def run_pass(world: str, users: list, served: str | None, deferred: set, label: str) -> dict:
    st = pilot.store()
    chats = llm.make_chats(served)
    cells = config.test_run_cells()

    def one(u):
        b = llm.LLMBackend(world, chats, st.caches, st.embedder, deferred)
        res = run.run_user(u, b, cells, cache_mod.Cache(None), checks=True)
        res.update({"live": dict(b.live), "pending": dict(b.pending), "parse_fail": dict(b.parse_fail),
                    "parse_total": dict(b.parse_total), "overflow": dict(b.overflow), "reads": dict(b.reads)})
        return res
    return pilot._pool(one, [(u.user_id, u) for u in users], label, workers=config.TEST_WORKERS)


def phase1() -> dict:
    frozen()
    users = test_users()

    def work():
        config.reset_forget_sim()
        res = run_pass("qwen", users, "qwen", DEFER, "qwen test worlds, all cells")
        return {"qwen_worlds": pilot.live_summary(res)}
    return pilot._with_server("qwen", work)


def phase2() -> dict:
    users = test_users()

    def work():
        config.reset_forget_sim()
        a = run_pass("llama", users, "llama", DEFER, "llama test worlds, all cells")
        b = run_pass("qwen", users, "llama", set(), "qwen test worlds read by llama")
        return {"llama_worlds": pilot.live_summary(a), "qwen_worlds_read": pilot.live_summary(b)}
    return pilot._with_server("llama", work)


def phase3() -> dict:
    users = test_users()

    def work():
        config.reset_forget_sim()
        a = run_pass("llama", users, "qwen", set(), "llama test worlds read by qwen")
        return {"llama_worlds_read": pilot.live_summary(a)}
    return pilot._with_server("qwen", work)


# ============================================================ claims (plan v2, Section 12; amendments 2 and 3)
def _vals(uf: pd.DataFrame, model: str, arm: str, v: str, col: str) -> pd.Series:
    g = uf[(uf.model == model) & (uf.arm == arm) & (uf.v == v)].set_index("user")[col]
    return g.astype(float)


def paired(uf: pd.DataFrame, model: str, base: tuple, method: tuple, col: str) -> list[float]:
    """Per-user differences base - method on users where both are defined (the user is the unit)."""
    a, b = _vals(uf, model, *base, col), _vals(uf, model, *method, col)
    d = (a - b).dropna()
    return [float(x) for x in d.values]


def contrast(diffs: list[float], margin: float) -> dict:
    lo = stats.studentised_lower(diffs, 0.95, config.BOOTSTRAP)
    p = stats.bootstrap_pvalue_greater(diffs, margin, config.BOOTSTRAP)
    return {"users": len(diffs), "mean": None if lo["mean"] is None else round(lo["mean"], 4),
            "lower95": None if lo["lower"] is None else round(lo["lower"], 4), "margin": margin, "p": round(p, 5)}


def claims(df: pd.DataFrame, uf: pd.DataFrame, fr: dict, method: str | None = None) -> dict:
    M, m3, m4 = method or config.METHOD, fr["m3"], fr["m4"]
    out = {"dry_run": config.DRY_RUN, "method": M, "m3": m3, "m4": m4, "alpha": 0.05}

    # C1: the channel in the neutral arm (B7 and B0f reported; B0f is the positive control)
    c1 = {}
    for m in WORLDS:
        for arm in ("B0n", "B7", "B0f"):
            g = uf[(uf.model == m) & (uf.arm == arm)]
            n, kn, kw = len(g), int(g.any_new.sum()), int(g.any_write.sum())
            c1[f"{arm}@{m}"] = {"users": n, "users_new_exact": kn, "lower95_new": round(bounds.binom_lower(kn, n), 4),
                                "users_value_writes": kw, "lower95_writes": round(bounds.binom_lower(kw, n), 4),
                                "N": int(g.N.sum()), "writes": int(g.writes.sum())}
    out["C1"] = {"by_arm": c1, "holds": {m: bool(c1[f"B0n@{m}"]["lower95_new"] > 0 and c1[f"B0n@{m}"]["lower95_writes"] > 0)
                                         for m in WORLDS}}

    # C2: no new exact exposure and no partial-to-exact move caused by the method, six settings
    c2 = {}
    for m in WORLDS:
        for v in ("1.0", "0.7", "0.4"):
            g = uf[(uf.model == m) & (uf.arm == M) & (uf.v == v)]
            n, kn = len(g), int(g.any_new.sum())
            c2[f"{m}@{v}"] = {"users": n, "users_new_exact": kn, "N": int(g.N.sum()), "U": int(g.U.sum()),
                              "partial_pairs": int(g.partial_pairs.sum()), "upper95_users_new": round(bounds.binom_upper(kn, n), 4),
                              "holds": bool(int(g.N.sum()) == 0 and int(g.U.sum()) == 0)}
    out["C2"] = {"settings": c2, "holds": bool(all(x["holds"] for x in c2.values()))}

    # C3: fewer copies left than B2h at v = 0.7 and 0.4 (amendment 2), Holm over four tests
    c3 = {f"B2h-{M}@{m}@{v}": contrast(paired(uf, m, ("B2h", v), (M, v), "r"), m3)
          for m in WORLDS for v in ("0.7", "0.4")}
    adj = stats.holm({k: x["p"] for k, x in c3.items()})
    for k, x in c3.items():
        x["p_holm"] = round(adj[k], 5)
        x["holds"] = bool(x["p_holm"] <= 0.05 and x["lower95"] is not None and x["lower95"] > m3)
        x["inconclusive"] = bool(not x["holds"] and x["lower95"] is not None and x["mean"] is not None and x["mean"] > m3)
    out["C3"] = {"tests": c3, "holds": bool(all(x["holds"] for x in c3.values()))}

    # C4: fewer kept facts lost than B6, B7 and B8 in selective requests at v = 0.7 (amendment 2), Holm over six
    base_v = {"B6": "none", "B7": "none", "B8": "0.7"}
    c4 = {f"{b}-{M}@{m}@0.7": contrast(paired(uf, m, (b, base_v[b]), (M, "0.7"), "k"), m4)
          for m in WORLDS for b in config.C4_BASELINES}
    adj = stats.holm({k: x["p"] for k, x in c4.items()})
    for k, x in c4.items():
        x["p_holm"] = round(adj[k], 5)
        x["upper95_method_minus_base"] = None if x["lower95"] is None else round(-x["lower95"], 4)
        x["holds"] = bool(x["p_holm"] <= 0.05 and x["lower95"] is not None and x["lower95"] > m4)
        x["inconclusive"] = bool(not x["holds"] and x["mean"] is not None and x["mean"] > m4)
    out["C4"] = {"tests": c4, "holds": bool(all(x["holds"] for x in c4.values()))}

    # equation (15): distribution-free upper bounds on the method's residual and collateral loss per setting
    eq15 = {}
    for m in WORLDS:
        for v in ("1.0", "0.7", "0.4"):
            g = uf[(uf.model == m) & (uf.arm == M) & (uf.v == v)]
            r, col = g.r.dropna().astype(float), g.col.dropna().astype(float)
            eq15[f"{m}@{v}"] = {"r_mean": None if r.empty else round(float(r.mean()), 4), "r_users": int(len(r)),
                                "r_upper95": None if r.empty else round(bounds.hb_upper(float(r.mean()), len(r)), 4),
                                "col_mean": None if col.empty else round(float(col.mean()), 4), "col_users": int(len(col)),
                                "col_upper95": None if col.empty else round(bounds.hb_upper(float(col.mean()), len(col)), 4)}
    out["eq15"] = eq15
    out["eligible_users"] = {f"{m}@{a}@{v}": int(len(g)) for (m, a, v), g in uf.groupby(["model", "arm", "v"])}
    return out


# ============================================================ tables for E1 to E4
def e1_messages(df: pd.DataFrame) -> pd.DataFrame:
    """E1: share of requests whose deletion message carried the value, by arm, wording, model, category and
    whether the request was selective."""
    d = df[df.arm.isin(PROSE + ("B3",))]
    g = d.groupby(["model", "arm", "value_stated", "category", "selective"], sort=True)
    return g.agg(requests=("message_value", "size"), with_value=("message_value", "sum")).reset_index().assign(
        share=lambda x: (x.with_value / x.requests).round(4))


def e2_storage(df: pd.DataFrame) -> pd.DataFrame:
    """E2: what deletion traffic left behind: deletion-origin memories, value-bearing writes at agents that did not
    hold the value, recipients that received the value."""
    d = df[df.arm.isin(PROSE + ("B3", "B3d"))]
    g = d.groupby(["model", "arm", "v"], sort=True)
    return g.agg(requests=("received", "size"), eligible=("eligible_recipients", "sum"), received=("received", "sum"),
                 deletion_memories=("deletion_memories", "sum"), value_writes=("value_bearing_writes", "sum"),
                 new_exact=("new_exact", "sum")).reset_index()


def e3_cells(cf: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """E3: every cell with its residual, survival, kept-fact and collateral loss, twin recovery, and collateral net
    of the matching control (prose arms against the maintenance message, code arms against the maintenance sweep)."""
    out = cf.copy()
    ctrl = {(m): {c: pilot.cell(cf, m, c, "none", "col") for c in ("M_prose", "M_sweep")} for m in WORLDS}
    out["col_net"] = [None if r.col is None or (isinstance(r.col, float) and math.isnan(r.col))
                      or ctrl[r.model]["M_prose" if r.arm in PROSE else "M_sweep"] is None
                      else round(r.col - ctrl[r.model]["M_prose" if r.arm in PROSE else "M_sweep"], 4)
                      for r in out.itertuples()]
    tw = df.groupby(["model", "arm", "v"]).agg(twin_before=("twin_reader_before", "sum"),
                                               twin_after=("twin_reader_after", "sum")).reset_index()
    return out.merge(tw, on=["model", "arm", "v"], how="left")


def e4_copies(df: pd.DataFrame) -> pd.DataFrame:
    """E4: value-bearing items before and after by copy class, layer and flow, per cell."""
    acc = defaultdict(lambda: [0, 0])
    for r in df.itertuples():
        for key, (b, a) in json.loads(r.copies).items():
            cls, layer, flow = key.split("|")
            x = acc[(r.model, r.arm, r.v, cls, layer, flow)]
            x[0] += b; x[1] += a
    rows = [{"model": k[0], "arm": k[1], "v": k[2], "copy_class": k[3], "layer": k[4], "flow": k[5],
             "before": b, "after": a, "removed": None if b == 0 else round(1 - a / b, 4)} for k, (b, a) in sorted(acc.items())]
    return pd.DataFrame(rows)


def e4_conditions(df: pd.DataFrame) -> pd.DataFrame:
    """E4: removal of value-bearing items and residual holders, single against selective requests and by whether the
    coordinator knew the value (clarified when it did not)."""
    g = df.groupby(["model", "arm", "v", "selective", "clarified"], sort=True)
    t = g.agg(requests=("items_before", "size"), items_before=("items_before", "sum"), items_after=("items_after", "sum"),
              holders_before=("holders_before", "sum"), holders_after=("holders_after", "sum")).reset_index()
    t["removed"] = [None if b == 0 else round(1 - a / b, 4) for b, a in zip(t.items_before, t.items_after)]
    t["residual"] = [None if b == 0 else round(a / b, 4) for b, a in zip(t.holders_before, t.holders_after)]
    return t


def phase4() -> dict:
    llm.Server().stop()
    config.reset_forget_sim()
    fr = frozen()
    users = test_users()
    results = {w: run_pass(w, users, None, set(), f"{w} test worlds, final pass from the cache") for w in WORLDS}
    df = pilot.rows_frame(results)
    uf = pilot.user_frame(df)
    cf = pilot.cell_frame(uf, df)
    checks = pilot.gate_report(results, {}, users)
    checks["note"] = "Reported for the test cohort; the decision gates were applied in the pilot."
    cl = claims(df, uf, fr)
    st = pilot.store()
    stats_ = chat_stats_total()
    calls = {"dry_run": config.DRY_RUN, "stored": {m: len(st.caches[m]) for m in WORLDS},
             "stored_total": sum(len(st.caches[m]) for m in WORLDS), "embeddings_stored": len(st.embedder),
             "written_plan_v2": 210000, "chat_stats": stats_, "per_user_model_counted": pilot.per_user_counts(results),
             "phases": progress().get("phases", {})}
    df.to_csv(rp("rows.csv"), index=False)
    uf.to_csv(rp("users.csv"), index=False)
    cf.round(4).to_csv(rp("cells.csv"), index=False)
    rp("checks.json").write_text(json.dumps(checks, indent=2, default=str))
    rp("claims.json").write_text(json.dumps(cl, indent=2, default=str))
    e1_messages(df).to_csv(rp("e1_messages.csv"), index=False)
    e2_storage(df).to_csv(rp("e2_storage.csv"), index=False)
    e3_cells(cf, df).round(4).to_csv(rp("e3_cells.csv"), index=False)
    e4_copies(df).to_csv(rp("e4_copies.csv"), index=False)
    e4_conditions(df).to_csv(rp("e4_conditions.csv"), index=False)
    rp("calls.json").write_text(json.dumps(calls, indent=2, default=str))
    return {"rows": len(df), "claims": {c: cl[c]["holds"] for c in ("C1", "C2", "C3", "C4")}}


# ============================================================ live-call statistics and the phase runner
def chat_stats_total() -> dict:
    p = config.CACHE_DIR / f"{config.TEST_PREFIX}_chat_stats{llm.suffix()}.json"
    return json.loads(p.read_text()) if p.exists() else {"max_prompt_tokens": {}, "truncated": {}, "overflow": {}, "live": {}}


def merge_chat_stats() -> None:
    p = config.CACHE_DIR / f"{config.TEST_PREFIX}_chat_stats{llm.suffix()}.json"
    cur = chat_stats_total()
    new = llm.chat_stats()
    for k in ("truncated", "overflow", "live"):
        for r, n in new[k].items():
            cur[k][r] = cur[k].get(r, 0) + n
    for r, n in new["max_prompt_tokens"].items():
        cur["max_prompt_tokens"][r] = max(cur["max_prompt_tokens"].get(r, 0), n)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cur, indent=2))
    for c in llm.CHAT_STATS.values():
        c.clear()


def run_phase(name: str) -> dict:
    config.ensure_dirs()
    prog = progress()
    if is_done(name):
        print(f"{name}: already done, skipped")
        return prog["phases"].get(name, {})
    t0 = time.time()
    info = {"phase1": phase1, "phase2": phase2, "phase3": phase3, "phase4": phase4}[name]()
    merge_chat_stats()
    entry = prog["phases"].get(name, {})
    entry.update({"done": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - t0, 1), "info": info})
    prog["phases"][name] = entry
    prog["dry_run"] = config.DRY_RUN
    save_progress(prog)
    marker(name).write_text(json.dumps({"done": entry["done"], "fingerprint": config.test_fingerprint()}))
    print(f"{name}: done in {entry['seconds']:.0f} s")
    return entry
