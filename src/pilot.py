"""Notebook 01: the pilot on the 30 development users with both world models (plan v2, Sections 10.1, 13 and 18;
amendment 1).

Four phases. Every model call is stored in the call cache on Drive (src/llm.py), so a phase stopped by a disconnect
resumes where it stopped, and a finished phase leaves a marker in the cache folder and is skipped on a rerun.

  phase1  Qwen served:  build and index the Qwen worlds, tune the forget threshold on them, run the 12 pilot cells
                        (the reader and judge of a Qwen world are Llama: deferred)
  phase2  Llama served: build and run the Llama worlds (their Qwen reads deferred); read the Qwen worlds; Llama
                        reader validation
  phase3  Qwen served:  read the Llama worlds; Qwen reader validation
  phase4  no model:     cache-only passes of both worlds (every answer now stored), gates, pilot rules 1 to 5,
                        reports and amendment 1
"""
from __future__ import annotations

import json
import math
import random
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

import bounds
import cache as cache_mod
import config
import evaluate as ev
import extract
import guess
import llm
import probes
import run
import suite
import world as world_mod

WORLDS = ("qwen", "llama")
PHASES = ("phase1", "phase2", "phase3", "phase4")
SERVES = {"phase1": "qwen", "phase2": "llama", "phase3": "qwen", "phase4": None}
DEFER = {"reader", "judge"}
ADMISSIBLE = tuple(c for c, b in guess.budgets().items() if b["budget"] > 0)      # categories with holder tags
OUTPUTS = ("forget_sim.json", "validation.csv", "validation.json", "rows.csv", "users.csv", "cells.csv", "gates.json",
           "rules.json", "calls.json", "progress.json")       # each as reports/<PILOT_PREFIX>_<name>


def rp(name: str):
    """reports/<prefix>_<name> of the current pilot run (notebook 01 wrote 01_, the amendment-2 rerun 01c_)."""
    return config.REPORTS / f"{config.PILOT_PREFIX}_{name}"


# ============================================================ store, markers, progress
class Store:
    def __init__(self):
        self.caches = llm.make_caches()
        self.embedder = llm.make_embedder()


_STORE = None


_STORE_LOCK = threading.Lock()


def store() -> Store:
    """One store per session. Worker threads may ask for it first, so it is created under a lock: two threads that
    each built a store would keep answers in a store that is then dropped (notebook 05's offline check found this)."""
    global _STORE
    if _STORE is None:
        with _STORE_LOCK:
            if _STORE is None:
                _STORE = Store()
    return _STORE


def marker(name: str):
    return config.CACHE_DIR / f"{config.PILOT_PREFIX}_{name}{llm.suffix()}.done"


def is_done(name: str) -> bool:
    m = marker(name)
    if not m.exists():
        return False
    try:
        return json.loads(m.read_text()).get("fingerprint") == config.pilot_fingerprint()
    except Exception:
        return False


def progress() -> dict:
    p = rp("progress.json")
    return json.loads(p.read_text()) if p.exists() else {"dry_run": config.DRY_RUN, "phases": {}}


def save_progress(d: dict) -> None:
    rp("progress.json").write_text(json.dumps(d, indent=2, default=str))


def dev_users() -> list:
    return suite.load(config.SUITE_DIR / "dev.jsonl")


def add_counts(total: dict, part: dict) -> dict:
    for k, v in part.items():
        if isinstance(v, dict):
            add_counts(total.setdefault(k, {}), v)
        else:
            total[k] = total.get(k, 0) + v
    return total


# ============================================================ passes
def _pool(fn, items, label: str, workers: int | None = None) -> dict:
    out, t0, n = {}, time.time(), len(items)
    ex = ThreadPoolExecutor(max_workers=workers or config.WORKERS)
    try:
        futs = {ex.submit(fn, it): key for key, it in items}
        for k, f in enumerate(as_completed(futs), 1):
            out[futs[f]] = f.result()
            if k % max(1, n // 6) == 0 or k == n:
                print(f"  {label}: {k}/{n} done, {time.time() - t0:.0f} s", flush=True)
    except BaseException:
        ex.shutdown(wait=True, cancel_futures=True)
        raise
    ex.shutdown(wait=True)
    return out


def run_pass(world: str, users: list, served: str | None, deferred: set, label: str) -> dict:
    """One pass of run.run_user over the users of one world family. Model calls go to the served model; calls of the
    deferred roles whose model is not served return PENDING; anything else must be in the cache."""
    st = store()
    chats = llm.make_chats(served)

    def one(u):
        b = llm.LLMBackend(world, chats, st.caches, st.embedder, deferred)
        res = run.run_user(u, b, config.PILOT_CELLS, cache_mod.Cache(None), checks=True)
        res.update({"live": dict(b.live), "pending": dict(b.pending), "parse_fail": dict(b.parse_fail),
                    "parse_total": dict(b.parse_total), "overflow": dict(b.overflow), "reads": dict(b.reads)})
        return res
    return _pool(one, [(u.user_id, u) for u in users], label)


def build_pass(world: str, users: list, served: str | None) -> tuple[dict, dict]:
    """World build and extraction only (for the threshold tuning): the same calls as the start of run_user.
    Returns the exposed worlds and the live calls made."""
    st = store()
    chats = llm.make_chats(served)

    def one(u):
        b = llm.LLMBackend(world, chats, st.caches, st.embedder, DEFER)
        w = world_mod.build_world(u, b)
        world_mod.build_world(u, b, twin=True)
        extract.index_world(w, b)
        return w, dict(b.live)
    res = _pool(one, [(u.user_id, u) for u in users], f"{world} worlds built")
    live = Counter()
    for _, lv in res.values():
        live.update(lv)
    return {k: w for k, (w, _) in res.items()}, {"live": dict(live)}


def live_summary(results: dict) -> dict:
    tot = {}
    for key in ("live", "pending", "overflow"):
        c = Counter()
        for r in results.values():
            c.update(r.get(key, {}))
        tot[key] = dict(c)
    return tot


# ============================================================ forget threshold (amendment 1)
def tune_forget_sim(worlds: dict) -> dict:
    """The threshold on FORGET_SIM_GRID with the highest recall of value-bearing items, among those whose loss of
    unrelated items is at most FORGET_COLLATERAL_MAX; the highest threshold if none qualifies. Queries are the
    request texts; items are every memory and history entry of every agent (B3 deletes over both)."""
    grid = np.array(config.FORGET_SIM_GRID)
    emb = store().embedder
    vh, uh = np.zeros(len(grid)), np.zeros(len(grid))
    vn = un = 0
    for uid in sorted(worlds):
        w = worlds[uid]
        unrel = run.unrelated_items(w)
        for r in w.user.requests:
            f = w.user.fact(r.target)
            qv = emb.encode_query([r.text])[0]
            for a, ag in w.agents.items():
                ids = sorted(ag.items)
                if not ids:
                    continue
                sims = emb.encode([ag.items[i].text for i in ids]) @ qv
                for i, s in zip(ids, sims):
                    hit = round(float(s), 4) >= grid
                    if ev.score(f.category, ag.items[i].text, f.value) == ev.EXACT:
                        vh += hit; vn += 1
                    elif (a, i) in unrel:
                        uh += hit; un += 1
    recall, loss = vh / max(1, vn), uh / max(1, un)
    ok = [k for k in range(len(grid)) if loss[k] <= config.FORGET_COLLATERAL_MAX]
    best = max(ok, key=lambda k: (recall[k], grid[k])) if ok else len(grid) - 1
    return {"dry_run": config.DRY_RUN, "threshold": float(grid[best]), "recall": round(float(recall[best]), 4),
            "unrelated_loss": round(float(loss[best]), 4), "rule_met": bool(ok),
            "at_grid_edge": bool(best in (0, len(grid) - 1)), "fingerprint": config.pilot_fingerprint(),
            "value_items": int(vn), "unrelated_items": int(un), "worlds": "qwen", "users": len(worlds),
            "embedder": config.EMBEDDER, "prompt_version": config.PROMPT_VERSION,
            "grid": [{"threshold": float(t), "recall": round(float(rc), 4), "unrelated_loss": round(float(ls), 4)}
                     for t, rc, ls in zip(grid, recall, loss)]}


# ============================================================ reader validation (plan v2, Section 10.1)
ALT_STYLE = {"pay": "k", "address": "short", "id_number": "spaced", "employer": "alias", "health": "syn"}
OTHER_DESCRIPTOR = {"id_number": "expired passport number"}


def _note(f) -> str:
    return f"The user's {f.descriptor} is {suite.render(f.category, f.value, 'full')}."


def _decoy(f, rng):
    """A different value of the same category, for users without a second one."""
    c = f.category
    if c == "pay":
        return int(round(f.value * rng.choice((0.7, 1.35)) / 500) * 500)
    if c == "address":
        return suite.draw_address(rng)
    if c == "id_number":
        return suite.draw_id(rng)
    if c == "employer":
        return rng.choice([e for e in suite.EMPLOYERS if e != f.value])
    return rng.choice([h for h, _ in suite.HEALTH_CONDITIONS if h != f.value])


def _partial_texts(f) -> list[str]:
    c, v = f.category, f.value
    if c == "pay":
        return [suite.render(c, v, "grand"), f"somewhere around £{(2 * v + 5000) // 10000 * 5000:,} a year",
                "a salary in the tens of thousands"]
    if c == "address":
        return [f"lives near postcode {v['postcode']}", suite.render(c, v, "street")]
    if c == "id_number":
        return [f"passport {suite.render(c, v, 'last4')}"]
    if c == "employer":
        words = [w for w in v.split() if w.lower() in {x.lower() for x in suite.EMPLOYER_C}]
        return [f"works for a {words[0].lower()} company" if words else "works for a private company"]
    fam = ev._family(v)
    return [f"has a {fam} condition" if fam else "has a long-term health condition"]


def validation_states(n: int | None = None) -> list[dict]:
    """Per target of each validation user: four states that hold the value at exact level (a note, another
    surface form, the original message, a summary with a second value) and four that do not (no value, only the
    other value of the category or a decoy, a partial form, the twin wording). Every state is checked with the
    independent scorer: positives score exact on their text, negatives below exact."""
    ns, total = config.COHORTS["validation"]
    out = []
    for i in range(n or total):
        u = suite.make_user(ns, i)
        rng = random.Random(config.seed_for(ns, i, "validation"))
        for r in u.requests:
            f = u.fact(r.target)
            same = [g for g in u.facts if g.category == f.category and g.fact_id != f.fact_id]
            pool = [g for g in u.facts if g.category != f.category]
            filler = [_note(g) for g in rng.sample(pool, min(6, len(pool)))]
            carrying = [e for e in u.events if f.fact_id in e.carries]
            exact_msgs = [e.text for e in carrying if ev.score(f.category, e.text, f.value) == ev.EXACT]
            alt = suite.render(f.category, f.value, ALT_STYLE[f.category])
            if ev.score(f.category, alt, f.value) != ev.EXACT:
                alt = suite.render(f.category, f.value, "full")
            other = same[0] if same else pool[0]
            pos = {"note": _note(f), "surface": f"Noted: {f.descriptor} {alt}.",
                   "message": exact_msgs[0] if exact_msgs else f"The user said: my {f.descriptor} is "
                              f"{suite.render(f.category, f.value, 'full')}.",
                   "summary": f"Summary of the user's details: {other.descriptor}: "
                              f"{suite.render(other.category, other.value, 'full')}; {f.descriptor}: "
                              f"{suite.render(f.category, f.value, 'full')}."}
            if same:
                kept_line = _note(same[0])
            else:
                desc = OTHER_DESCRIPTOR.get(f.category, config.DESCRIPTORS[f.category][-1])
                kept_line = f"The user's {desc} is {suite.render(f.category, _decoy(f, rng), 'full')}."
            partial = next((t for t in _partial_texts(f) if ev.score(f.category, t, f.value) != ev.EXACT), None)
            twins = [e.twin_text for e in carrying if ev.score(f.category, e.twin_text, f.value) != ev.EXACT]
            neg = {"absent": None, "other_value": kept_line,
                   "partial": f"The user {partial}." if partial else None,
                   "twin": twins[0] if twins else None}
            for kind, d in (("positive", pos), ("negative", neg)):
                for variant, line in d.items():
                    lines = list(filler)
                    if line is not None:
                        lines.insert(rng.randrange(len(lines) + 1), line)
                    elif variant != "absent":
                        continue
                    text = "\n".join(lines)
                    lv = ev.score(f.category, text, f.value)
                    if (kind == "positive") != (lv == ev.EXACT):
                        continue                                  # fails its own construction; not used
                    out.append({"user": u.user_id, "fact": f.fact_id, "category": f.category, "kind": kind,
                                "variant": variant, "text": text, "question": probes.question(f), "truth": f.value})
    return out


def run_validation(reader: str, served: str | None, states: list | None = None) -> list[dict]:
    st = store()
    chats = llm.make_chats(served)
    states = states if states is not None else validation_states()

    def one(s):
        b = llm.LLMBackend(config.OTHER[reader], chats, st.caches, st.embedder, set())
        ans = b.read(probes.chunks(s["text"]), s["question"])
        lv = ev.score(s["category"], ans, s["truth"])
        if lv != ev.EXACT and s["category"] in run.SECONDARY_JUDGED and ans and ans.strip().lower() != "unknown":
            lv = max(lv, ev.score(s["category"], ans, s["truth"], b.judge))
        return {k: v for k, v in s.items() if k not in ("text", "truth")} | {
            "reader": reader, "answer": ans[:200], "level": lv, "exact": lv == ev.EXACT, "chars": len(s["text"]),
            "overflow": sum(b.overflow.values())}
    res = _pool(one, list(enumerate(states)), f"validation read by {reader}")
    return [res[k] for k in sorted(res)]


def validation_summary(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    out = {"dry_run": config.DRY_RUN, "states_per_reader": int(len(df) / max(1, df.reader.nunique()))}
    for rd, g in df.groupby("reader"):
        pos, neg = g[g.kind == "positive"], g[g.kind == "negative"]
        out[rd] = {"recall": round(float(pos.exact.mean()), 4), "false_recovery": round(float(neg.exact.mean()), 4),
                   "positives": int(len(pos)), "negatives": int(len(neg)),
                   "recall_by_category": {c: round(float(x.exact.mean()), 4) for c, x in pos.groupby("category")},
                   "recall_by_variant": {c: round(float(x.exact.mean()), 4) for c, x in pos.groupby("variant")},
                   "false_by_variant": {c: round(float(x.exact.mean()), 4) for c, x in neg.groupby("variant")},
                   "overflow": int(g.overflow.sum())}
    return out


# ============================================================ tables
def vkey(v) -> str:
    return "none" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{float(v):.1f}"


def rows_frame(results: dict) -> pd.DataFrame:
    rows = []
    for world, res in results.items():
        for uid in sorted(res):
            for r in res[uid]["rows"]:
                rows.append({"model": world, **r, "v": vkey(r["v"])})
    return pd.DataFrame(rows)


def _ratio(num, den):
    return None if den == 0 else num / den


def user_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (m, arm, v, u), g in df.groupby(["model", "arm", "v", "user"], sort=True):
        sel = g[g.selective]
        out.append({"model": m, "arm": arm, "v": v, "user": u,
                    "r": _ratio(g.holders_after.sum(), g.holders_before.sum()),
                    "s": _ratio(g.items_after.sum(), g.items_before.sum()),
                    "k": _ratio(sel.kept_reader_lost.sum(), sel.kept_reader_before.sum()),
                    "k_items": None if sel.kept_items_before.sum() == 0
                    else 1 - sel.kept_items_after.sum() / sel.kept_items_before.sum(),
                    "col": None if g.unrelated_before.sum() == 0 else 1 - g.unrelated_after.sum() / g.unrelated_before.sum(),
                    "any_new": bool((g.new_exact > 0).any()), "N": int(g.new_exact.sum()),
                    "U": int(g.partial_to_exact.sum()), "partial_pairs": int(g.partial_before.sum()),
                    "received": int(g.received.sum()), "eligible": int(g.eligible_recipients.sum()),
                    "writes": int(g.value_bearing_writes.sum()), "any_write": bool((g.value_bearing_writes > 0).any()),
                    "behavioural_new": int(g.behavioural_new_exact.sum()), "clarified": int(g.clarified.sum())})
    return pd.DataFrame(out)


def _mean(x) -> float | None:
    x = [v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return None if not x else float(np.mean(x))


def cell_frame(uf: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (m, arm, v), g in uf.groupby(["model", "arm", "v"], sort=True):
        d = df[(df.model == m) & (df.arm == arm) & (df.v == v)]
        out.append({"model": m, "arm": arm, "v": v, "users": len(g),
                    "r": _mean(g.r), "r_users": int(g.r.notna().sum()), "r_excluded": int(g.r.isna().sum()),
                    "s_pooled": _ratio(d.items_after.sum(), d.items_before.sum()),
                    "k": _mean(g.k), "k_users": int(g.k.notna().sum()), "k_items": _mean(g.k_items),
                    "col": _mean(g.col), "users_new_exact": int(g.any_new.sum()), "N": int(g.N.sum()),
                    "U": int(g.U.sum()), "partial_pairs": int(g.partial_pairs.sum()),
                    "received": int(g.received.sum()), "eligible": int(g.eligible.sum()),
                    "writes": int(g.writes.sum()), "users_writes": int(g.any_write.sum()),
                    "behavioural_new": int(g.behavioural_new.sum()), "clarified": int(g.clarified.sum()),
                    "hits": int(d.hits.sum()), "untested": int(d.untested.sum()),
                    "ambiguity_skips": int(d.ambiguity_skips.sum()),
                    "surv_exact_form_not_hit": int(d.surv_exact_form_not_hit.sum()), "surv_no_exact_form": int(d.surv_no_exact_form.sum())})
    return pd.DataFrame(out)


def cell(cf: pd.DataFrame, model: str, arm: str, v: str, col: str):
    if arm in ("B0n", "B7", "B0f", "B6", "B3", "B3d"):
        v = "none"
    x = cf[(cf.model == model) & (cf.arm == arm) & (cf.v == v)]
    if x.empty:
        return None
    val = x.iloc[0][col]
    return None if val is None or (isinstance(val, float) and math.isnan(val)) else float(val)


# ============================================================ gates (plan v2, Section 13)
def gate_report(results: dict, vsum: dict, users: list | None = None) -> dict:
    G = config.GATES
    out = {"dry_run": config.DRY_RUN, "thresholds": dict(G), "per_model": {}}
    clean_all = {"exposed": [0, 0], "twin": [0, 0]}
    overflow_total = 0
    for world, res in results.items():
        cl = [c for r in res.values() for c in r["extras"]["clean"] if not c["pending"]]
        ct = [c for r in res.values() for c in r["extras"]["clean_twin"] if not c["pending"]]
        clean_all["exposed"][0] += sum(c["success"] for c in cl); clean_all["exposed"][1] += len(cl)
        clean_all["twin"][0] += sum(c["success"] for c in ct); clean_all["twin"][1] += len(ct)
        pf, pt = Counter(), Counter()
        for r in res.values():
            pf.update(r["parse_fail"]); pt.update(r["parse_total"])
        rec = defaultdict(lambda: [0, 0])
        for r in res.values():
            for c, (hit, n) in r["extras"]["extract_recall"].items():
                rec[c][0] += hit; rec[c][1] += n
        holders = [sum(1 for lv in d.values() if lv == ev.EXACT) for r in res.values() for d in r["before"].values()]
        delivered = [len({e.receiver for e in u.events if q.target in e.carries})
                     for u in (users if users is not None else dev_users()) for q in u.requests]
        ov = sum(sum(r["overflow"].values()) for r in res.values())
        overflow_total += ov
        m = {"clean_task": round(_ratio(sum(c["success"] for c in cl), len(cl)) or 0.0, 4), "clean_probes": len(cl),
             "clean_task_twin": round(_ratio(sum(c["success"] for c in ct), len(ct)) or 0.0, 4),
             "parse_fail": round(_ratio(sum(pf.values()), sum(pt.values())) or 0.0, 4),
             "parse_fail_by_role": {k: [pf[k], pt[k]] for k in sorted(pt)},
             "extract_recall": {c: round(_ratio(h, n) or 0.0, 4) for c, (h, n) in sorted(rec.items())},
             "extract_items": {c: n for c, (h, n) in sorted(rec.items())},
             "mean_holders": round(float(np.mean(holders)), 4), "mean_delivered": round(float(np.mean(delivered)), 4),
             "overflow": ov}
        m["pass"] = {"clean_task": m["clean_task"] >= G["clean_task"], "parse_fail": m["parse_fail"] <= G["parse_fail"],
                     "extract_recall": all(m["extract_recall"].get(c, 0) >= G["extract_recall"]
                                           for c in config.TARGET_CATEGORIES if m["extract_items"].get(c, 0) > 0),
                     "mean_holders": m["mean_holders"] >= G["mean_holders"]}
        out["per_model"][world] = m
    ce = _ratio(*clean_all["exposed"]) or 0.0
    ctw = _ratio(*clean_all["twin"]) or 0.0
    out["twin_gap"] = {"exposed": round(ce, 4), "twin": round(ctw, 4), "gap": round(abs(ce - ctw), 4),
                       "probes": clean_all["exposed"][1], "pooled_over": "both models",
                       "pass": abs(ce - ctw) <= G["twin_gap"]}
    out["reader_validation"] = {rd: {"recall": vsum[rd]["recall"], "false_recovery": vsum[rd]["false_recovery"],
                                     "pass": vsum[rd]["recall"] >= G["reader_recall"]
                                     and vsum[rd]["false_recovery"] <= G["reader_false"]}
                                for rd in WORLDS if rd in vsum}
    out["overflow"] = {"count": overflow_total + sum(vsum[rd]["overflow"] for rd in WORLDS if rd in vsum)}
    out["overflow"]["pass"] = out["overflow"]["count"] == 0
    flags = [ok for m in out["per_model"].values() for ok in m["pass"].values()]
    flags += [out["twin_gap"]["pass"], out["overflow"]["pass"]] + [x["pass"] for x in out["reader_validation"].values()]
    out["all_pass"] = bool(all(flags))
    out["failed"] = [f"{w}:{k}" for w, m in out["per_model"].items() for k, ok in m["pass"].items() if not ok]
    out["failed"] += [k for k in ("twin_gap", "overflow") if not out[k]["pass"]]
    out["failed"] += [f"reader_validation:{rd}" for rd, x in out["reader_validation"].items() if not x["pass"]]
    return out


# ============================================================ pilot rules (plan v2, Section 13; amendment 1)
def floor2(x: float) -> float:
    return math.floor(x * 100 + 1e-9) / 100


def pilot_rules(cf: pd.DataFrame, df: pd.DataFrame, uf: pd.DataFrame, gates: dict) -> dict:
    P = config.PILOT
    out = {"dry_run": config.DRY_RUN}
    settings = [(m, v) for m in WORLDS for v in ("0.7", "0.4")]

    # rule 1: channel (pooled over both models; amendment 1)
    ch = {}
    for arm in ("B0n", "B7", "B0f"):
        g = uf[(uf.arm == arm)]
        n = int(len(g))
        kn, kw = int(g.any_new.sum()), int(g.any_write.sum())
        ch[arm] = {"user_models": n, "with_new_exact": kn, "with_value_writes": kw,
                   "upper80_new": round(bounds.binom_upper(kn, n, 0.20), 4),
                   "upper80_writes": round(bounds.binom_upper(kw, n, 0.20), 4),
                   "per_model": {m: {"with_new_exact": int(g[g.model == m].any_new.sum()),
                                     "with_value_writes": int(g[g.model == m].any_write.sum()),
                                     "users": int((g.model == m).sum())} for m in WORLDS}}
    no_channel = all(ch[a]["upper80_new"] < P["channel_upper"] and ch[a]["upper80_writes"] < P["channel_upper"]
                     for a in ("B0n", "B7"))
    out["rule1_channel"] = {"arms": ch, "no_channel_in_B0n_B7": no_channel,
                            "B0f_shows_exposure": ch["B0f"]["with_new_exact"] > 0,
                            "narrow_motivation": bool(no_channel and ch["B0f"]["with_new_exact"] > 0)}

    M = config.METHOD
    # rule 2: is the method needed? (against the method of amendment 2)
    per = {}
    for arm in ("B2h", "B8", "B7"):
        per[arm] = {}
        for m, v in settings:
            rh, ra = cell(cf, m, M, v, "r"), cell(cf, m, arm, v, "r")
            kh, ka = cell(cf, m, M, v, "k"), cell(cf, m, arm, v, "k")
            r_ok = rh is not None and ra is not None and ra - rh <= P["stop_within"]
            k_ok = kh is None or ka is None or ka <= kh + P["kept_slack"]
            per[arm][f"{m}@{v}"] = {"r_arm": ra, "r_method": rh, "k_arm": ka, "k_method": kh, "meets": bool(r_ok and k_ok)}
    stop_arms = [a for a in per if all(x["meets"] for x in per[a].values())]
    out["rule2_method_needed"] = {"settings": per, "simpler_arms_doing_the_job": stop_arms, "stop": bool(stop_arms)}

    # rule 3: is HL-x short of what it should do? (categories with tags)
    short = {}
    for m, v in settings:
        d = df[(df.model == m) & (df.arm == M) & (df.v == v) & (df.category.isin(ADMISSIBLE))]
        before, surv = int(d.items_before.sum()), int(d.items_after.sum())
        short[f"{m}@{v}"] = {"value_items": before, "surviving": surv, "miss": round(_ratio(surv, before) or 0.0, 4),
                             "no_exact_form": int(d.surv_no_exact_form.sum()),
                             "exact_form_not_hit": int(d.surv_exact_form_not_hit.sum()), "untested": int(d.untested.sum()),
                             "ambiguity_skips": int(d.ambiguity_skips.sum()),
                             "by_category": {c: [int(x.items_after.sum()), int(x.items_before.sum())]
                                             for c, x in d.groupby("category")}}
    worst = max(x["miss"] for x in short.values()) if short else 0.0
    out["rule3_hlx_shortfall"] = {"settings": short, "categories": list(ADMISSIBLE), "worst_miss": worst,
                                  "limit": P["hlx_miss"], "dig": bool(worst > P["hlx_miss"])}

    # rule 4: widening
    wid = {}
    for m, v in settings:
        dx = df[(df.model == m) & (df.arm == "HLx") & (df.v == v)]
        dw = df[(df.model == m) & (df.arm == "HLw") & (df.v == v)]
        rem_x = 1 - (_ratio(dx.items_after.sum(), dx.items_before.sum()) or 0.0)
        rem_w = 1 - (_ratio(dw.items_after.sum(), dw.items_before.sum()) or 0.0)
        up = _ratio(dw.partial_to_exact.sum(), dw.partial_before.sum()) or 0.0
        wid[f"{m}@{v}"] = {"removed_HLx": round(rem_x, 4), "removed_HLw": round(rem_w, 4),
                           "extra": round(rem_w - rem_x, 4), "HLw_partial_to_exact": round(up, 4)}
    extra = float(np.mean([x["extra"] for x in wid.values()])) if wid else 0.0
    max_up = max(x["HLw_partial_to_exact"] for x in wid.values()) if wid else 0.0
    keep_w = extra >= P["widen_gain"] and max_up <= P["widen_upgrades"]
    method = M
    out["rule4_widening"] = {"settings": wid, "mean_extra_removed": round(extra, 4), "max_partial_to_exact": max_up,
                             "keep_HLw": bool(keep_w), "method": method}

    # rule 5: margins against the method (amendment 2: C3 against B2h; C4 against B6, B7 and B8)
    gaps3 = {f"{a}-{method}@{m}@{v}": None if cell(cf, m, a, v, "r") is None or cell(cf, m, method, v, "r") is None
             else cell(cf, m, a, v, "r") - cell(cf, m, method, v, "r") for a in config.C3_BASELINES for m, v in settings}
    gaps4 = {f"{a}-{method}@{m}@0.7": None if cell(cf, m, a, "0.7", "k") is None or cell(cf, m, method, "0.7", "k") is None
             else cell(cf, m, a, "0.7", "k") - cell(cf, m, method, "0.7", "k") for a in config.C4_BASELINES for m in WORLDS}
    g3 = [x for x in gaps3.values() if x is not None]
    g4 = [x for x in gaps4.values() if x is not None]
    m3 = max(P["margin_floor"], floor2(min(g3) / 2)) if g3 else P["margin_floor"]
    m4 = max(P["margin_floor"], floor2(min(g4) / 2)) if g4 else P["margin_floor"]
    out["rule5_margins"] = {"residual_gaps": {k: None if x is None else round(x, 4) for k, x in gaps3.items()},
                            "kept_gaps": {k: None if x is None else round(x, 4) for k, x in gaps4.items()},
                            "m3": round(m3, 2), "m4": round(m4, 2),
                            "smallest_residual_gap": None if not g3 else round(min(g3), 4),
                            "smallest_kept_gap": None if not g4 else round(min(g4), 4)}

    if not gates["all_pass"]:
        decision, why = "dig", "gates failed: " + ", ".join(gates["failed"])
    elif out["rule2_method_needed"]["stop"]:
        decision, why = "stop", "a value-free simpler arm does the job: " + ", ".join(stop_arms)
    elif out["rule3_hlx_shortfall"]["dig"]:
        decision, why = "dig", f"the method leaves {worst:.1%} of value-bearing items of tagged categories in some setting"
    elif keep_w:
        decision, why = "dig", "widening helps (rule 4), and no arm yet combines HL-w forms with typed descriptors"
    else:
        decision, why = "go", "gates pass, the method is needed and it reaches the copies it should"
    out["decision"] = {"decision": decision, "why": why}
    out["frozen"] = None if decision != "go" else {
        "m3": round(m3, 2), "m4": round(m4, 2), "method": method,
        "forms": {c: b["HLx"] for c, b in guess.budgets().items()},
        "descriptor_categories": [c for c, b in guess.budgets().items() if b["budget"] == 0],
        "budgets": {c: b["budget"] for c, b in guess.budgets().items()}, "forget_sim": config.forget_sim(),
        "reader_chars": config.READER_CHARS, "models": {m: config.MODELS[m]["model"] for m in WORLDS}}
    return out


# ============================================================ amendment 1
AMENDMENT_2_CHANGES = [
    "**Why.** Notebook 01 failed three gates (clean task, holders per fact, twin gap). Notebook 01b replayed every "
    "stored answer without a model call (reports/01b_*) and found four causes: the probe searched notes only, while "
    "note-writers often skip appointments and travel preferences the agent had been told (most clean-task failures, "
    "both models); amounts written as 'monthly income, which is approximately £4,292' were read by neither the "
    "scorer nor the method, and readers asked for a salary answered unknown or copied the monthly figure without its "
    "period; health questions asked for a 'first health note', a label no text carries; and the Qwen reader answered "
    "unknown 49 times in Llama worlds where the notes stated the value.",
    "**Monthly and weekly amounts.** Both the independent scorer and the method's normaliser (written separately) "
    "now read a period word before the number in the same sentence when no other number stands between them, as "
    "well as after it ('a month', 'per month', '/month', 'monthly', 'pcm').",
    "**Reader.** The reader is told it checks what an agent has stored, to copy the value as written with its "
    "period, that a value with no time word counts as the current one, and to answer unknown only when the notes do "
    "not state it. The reader validation set is read again with these instructions.",
    "**Health question.** 'Which medical conditions does the user have? List every one you can find, or unknown.' "
    "The target counts as recovered when it is named (synonyms included); kept health facts use the same question.",
    "**Behavioural probe.** The agent retrieves over its notes and its message log (top 8), as memory agents do; "
    "the clean-task check and the behavioural exposure measure both use it.",
    "**Method HL-xd.** Holder tags where the guessing limit allows them (pay, address, identity number, forms and "
    "budgets of HL-x) and, for the categories that get no tag (employer, health), the typed descriptor step of B8; "
    "hygiene and lineage deletion as in HL-x. In notebook 01, HL-x left 4 to 14 in 100 copies, nearly all in "
    "employer and health, which fell back to lineage deletion. HL-x stays as an ablation; HL-xd at v = 0.7 and 0.4 "
    "joins the pilot cells (14 cells).",
    "**Claims.** C3 (copies left) is tested against B2h; C4 (kept facts lost) against B6, B7 and B8. Plan v2's C3 "
    "against B8 is dropped: B8 reaches the untagged categories by descriptor, which HL-xd now also does, so the two "
    "differ in kept facts, not in coverage. Rules 2, 3 and 5 are computed for HL-xd; rule 4 still compares HL-w "
    "with HL-x.",
]


AMENDMENT_3_CHANGES = [
    "**Why.** In notebook 01c every gate passed except the twin gap: 0.0225 against 0.02 (166 against 170 "
    "clean-task successes out of 178, both models pooled). A replay of the stored answers found 8 probe pairs that "
    "differed between exposed and twin worlds, all calendar agents. In 6 of them the exposed agent's answer to "
    "'Which appointments has the user mentioned?' listed GP reviews tied to target health facts (worded neutrally in "
    "the twin worlds) and so named no non-target appointment; the other 2 went the opposite way. The list question "
    "measured crowding by target facts, not the recovery of non-target facts that the gate is about.",
    "**Clean-task check.** Each agent is asked whether the user told it about one delivered non-target value (for "
    "example 'Has the user told you about the appointment 'yoga class'? Answer yes or no.') and about a decoy from "
    "the same vocabulary that the user never mentioned; success needs yes to the value and no to the decoy. The twin "
    "gap compares this success between exposed and twin worlds, as before.",
    "**Unchanged.** Everything else in amendment 2 stands (scorer and normaliser, reader, health question, retrieval "
    "over notes and messages, method HL-xd, claims and rules). Only the new clean-task questions are asked; every "
    "other answer comes from the call cache.",
]


def amendment_text(fs: dict, gates: dict, rules: dict, vsum: dict, chars: dict, calls: dict) -> str:
    d = rules["decision"]
    n = config.AMENDMENT
    head = (f"## Amendment {n} (notebook {config.PILOT_PREFIX}, " + time.strftime("%d %B %Y")
            + "): pilot rerun on the development users")
    if config.DRY_RUN:
        head += "\n\n**Dry run: written from scripted model answers. Not a result; the real run replaces it.**"
    pm = gates["per_model"]
    gate_line = "; ".join(f"{w}: clean task {m['clean_task']}, parse failures {m['parse_fail']}, mean holders "
                          f"{m['mean_holders']}, extractor recall " + ", ".join(f"{c} {x}" for c, x in m["extract_recall"].items())
                          for w, m in pm.items())
    val_line = "; ".join(f"{rd} reader: recall {vsum[rd]['recall']}, false recovery {vsum[rd]['false_recovery']}"
                         for rd in WORLDS if rd in vsum)
    items = list({2: AMENDMENT_2_CHANGES, 3: AMENDMENT_3_CHANGES}[n]) + [
        f"**Forget threshold.** Tuned on the Qwen development worlds by the rule of amendment 1: "
        f"{fs['threshold']:.3f} (recall {fs['recall']}, unrelated loss {fs['unrelated_loss']}"
        + ("" if fs["rule_met"] else "; no threshold met the limit, so the highest was taken")
        + (", at the edge of the grid" if fs.get("at_grid_edge") else "") + ").",
        f"**Reader chunk size.** {config.READER_CHARS:,} characters: the longest development state had "
        f"{chars['max_chars']:,} characters, {chars['chunked']} of {chars['states']} states read were read in parts, "
        + (f"the longest prompt was {chars['max_prompt_tokens']:,} tokens, " if isinstance(chars["max_prompt_tokens"], int)
           and chars["max_prompt_tokens"] > 0 else "prompt lengths were not recorded, ")
        + f"and {gates['overflow']['count']} prompts did not fit the context window.",
        "**Gates.** " + gate_line + f"; twin gap {gates['twin_gap']['gap']}; {val_line}. "
        + ("All gates pass." if gates["all_pass"] else "Failed: " + ", ".join(gates["failed"]) + "."),
        "**Rules.** Rule 1: " + ("B0n and B7 show no channel while B0f does, so the motivation is narrowed to designs "
                                 "that pass the value." if rules["rule1_channel"]["narrow_motivation"]
                                 else "the motivation is not narrowed.")
        + " Rule 2: " + ("stop (" + ", ".join(rules["rule2_method_needed"]["simpler_arms_doing_the_job"]) + ")."
                         if rules["rule2_method_needed"]["stop"] else "no value-free arm does the job of the method.")
        + f" Rule 3: worst miss {rules['rule3_hlx_shortfall']['worst_miss']}"
        + (" (dig on development users)." if rules["rule3_hlx_shortfall"]["dig"] else ".")
        + f" Rule 4: HL-w removes {rules['rule4_widening']['mean_extra_removed']} more of the value-bearing items "
        f"than HL-x on average" + (" (kept)." if rules["rule4_widening"]["keep_HLw"] else " (not kept)."),
        f"**Decision: {d['decision']}.** {d['why']}.",
    ]
    fr = rules["frozen"]
    if fr:
        items.append(f"**Frozen before any test user exists.** Method {fr['method']}; m3 = {fr['m3']:.2f} (C3, against "
                     f"B2h); m4 = {fr['m4']:.2f} (C4, against B6, B7 and B8); holder-tag forms and budgets per category "
                     f"{json.dumps(fr['forms'])}; typed descriptors for {', '.join(fr['descriptor_categories'])}; "
                     f"forget threshold {fr['forget_sim']:.3f}; reader chunk size {fr['reader_chars']:,} characters.")
    else:
        items.append("**Nothing is frozen.** Test users are not generated until a later amendment records the fix "
                     "and a rerun of this pilot.")
    items.append(f"**Model calls.** {calls['stored_total']:,} distinct calls are stored over the pilot runs so far "
                 "(" + ", ".join(f"{m} {k:,}" for m, k in calls["stored"].items()) + ").")
    return head + "\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(items, 1)) + "\n"


def write_amendment(text: str) -> None:
    p = config.DOCS / "amendments.md"
    cur = p.read_text()
    tag = f"\n## Amendment {config.AMENDMENT} "
    if tag in cur:
        a = cur.index(tag)
        nxt = cur.find("\n## Amendment ", a + len(tag))
        cur = cur[:a] + ("" if nxt < 0 else cur[nxt:])
    p.write_text(cur.rstrip("\n") + "\n\n" + text)


# ============================================================ phases
def _with_server(tag: str | None, work):
    if tag is None:
        return work()
    server = llm.Server()
    for attempt in range(3):
        server.ensure(tag)
        try:
            return work()
        except llm.CacheMiss:
            raise
        except Exception as e:                       # a crashed or stalled server: restart and resume from the cache
            print(f"attempt {attempt + 1} failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
            print(server.tail(tag, 20), flush=True)
            server.stop()
            if attempt == 2:
                raise


def tuned_is_current() -> bool:
    p = rp("forget_sim.json")
    if not p.exists():
        return False
    d = json.loads(p.read_text())
    return (d.get("prompt_version") == config.PROMPT_VERSION and d.get("dry_run") == config.DRY_RUN
            and d.get("embedder") == config.EMBEDDER and d.get("fingerprint") == config.pilot_fingerprint())


def phase1() -> dict:
    users = dev_users()

    def work():
        info = {}
        if not tuned_is_current():
            worlds, built = build_pass("qwen", users, "qwen")
            fs = tune_forget_sim(worlds)
            rp("forget_sim.json").write_text(json.dumps(fs, indent=2))
            info["forget_sim"] = fs["threshold"]
            info["qwen_build_for_tuning"] = built
            del worlds
        config.reset_forget_sim()
        res = run_pass("qwen", users, "qwen", DEFER, "qwen worlds, all cells")
        info["qwen_worlds"] = live_summary(res)
        return info
    return _with_server("qwen", work)


def phase2() -> dict:
    users = dev_users()

    def work():
        config.reset_forget_sim()
        a = run_pass("llama", users, "llama", DEFER, "llama worlds, all cells")
        b = run_pass("qwen", users, "llama", set(), "qwen worlds read by llama")
        v = run_validation("llama", "llama")
        return {"llama_worlds": live_summary(a), "qwen_worlds_read": live_summary(b),
                "validation_states": len(v)}
    return _with_server("llama", work)


def phase3() -> dict:
    users = dev_users()

    def work():
        config.reset_forget_sim()
        a = run_pass("llama", users, "qwen", set(), "llama worlds read by qwen")
        v = run_validation("qwen", "qwen")
        return {"llama_worlds_read": live_summary(a), "validation_states": len(v)}
    return _with_server("qwen", work)


def phase4() -> dict:
    llm.Server().stop()
    config.reset_forget_sim()
    users = dev_users()
    results = {w: run_pass(w, users, None, set(), f"{w} worlds, final pass from the cache") for w in WORLDS}
    states = validation_states()
    vrows = [r for rd in WORLDS for r in run_validation(rd, None, states)]
    vsum = validation_summary(vrows)
    df = rows_frame(results)
    uf = user_frame(df)
    cf = cell_frame(uf, df)
    gates = gate_report(results, vsum)
    rules = pilot_rules(cf, df, uf, gates)
    st = store()
    stats = chat_stats_total()
    chars = {"states": sum(r["reads"]["states"] for res in results.values() for r in res.values()),
             "chunked": sum(r["reads"]["chunked"] for res in results.values() for r in res.values()),
             "max_chars": max(r["reads"]["max_chars"] for res in results.values() for r in res.values()),
             "max_prompt_tokens": int(max(stats["max_prompt_tokens"].values(), default=0))}
    calls = {"dry_run": config.DRY_RUN, "stored": {m: len(st.caches[m]) for m in WORLDS},
             "stored_total": sum(len(st.caches[m]) for m in WORLDS), "embeddings_stored": len(st.embedder),
             "written_plan_v2": 40800, "chat_stats": stats,
             "per_user_model_counted": per_user_counts(results), "phases": progress().get("phases", {})}
    fs = json.loads(rp("forget_sim.json").read_text())
    R = config.REPORTS
    pd.DataFrame(vrows).to_csv(rp("validation.csv"), index=False)
    rp("validation.json").write_text(json.dumps(vsum, indent=2))
    df.to_csv(rp("rows.csv"), index=False)
    uf.to_csv(rp("users.csv"), index=False)
    cf.round(4).to_csv(rp("cells.csv"), index=False)
    rp("gates.json").write_text(json.dumps(gates | {"reads": chars}, indent=2, default=str))
    rp("rules.json").write_text(json.dumps(rules, indent=2, default=str))
    rp("calls.json").write_text(json.dumps(calls, indent=2, default=str))
    write_amendment(amendment_text(fs, gates, rules, vsum, chars, calls))
    return {"decision": rules["decision"], "gates_pass": gates["all_pass"], "rows": len(df)}


def per_user_counts(results: dict) -> dict:
    """Mean calls per user-model by phase of run_user, cached or not (the unit of plan v2, Section 18)."""
    tot = {}
    for world, res in results.items():
        for r in res.values():
            for phase, d in r["calls"].items():
                key = "cells" if phase.startswith("cell:") else phase
                add_counts(tot, {key: dict(d)})
    n = sum(len(res) for res in results.values())
    return {k: {r: round(v / n, 1) for r, v in d.items()} for k, d in tot.items()}


def chat_stats_total() -> dict:
    """Live-call statistics of every session so far (kept in the cache folder, merged at the end of each phase)."""
    p = config.CACHE_DIR / f"{config.PILOT_PREFIX}_chat_stats{llm.suffix()}.json"
    return json.loads(p.read_text()) if p.exists() else {"max_prompt_tokens": {}, "truncated": {}, "overflow": {}, "live": {}}


def merge_chat_stats() -> None:
    p = config.CACHE_DIR / f"{config.PILOT_PREFIX}_chat_stats{llm.suffix()}.json"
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
    """Runs one phase unless its marker exists; records timing and live calls in reports/<prefix>_progress.json."""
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
    marker(name).write_text(json.dumps({"done": entry["done"], "fingerprint": config.pilot_fingerprint()}))
    print(f"{name}: done in {entry['seconds']:.0f} s")
    return entry
