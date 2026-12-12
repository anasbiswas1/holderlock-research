"""Notebook 03: E5, what guessing through the holder tags can gain (plan v2, Sections 5, 7 and 11; equations 12, 13
and 16). The method's tags are those of HL-x (HL-xd uses the same forms and budgets); every check below goes through
the real POPRF, the real board and the coordinator's metering.

  programmatic   a curious agent that knows the generator's prior checks its q most likely exact values against
                 the posted board and answers with the hit or with its next guess (equation 12); two colluding
                 agents pool their checks; a request beyond the quota is refused
  dictionary     B4: the same board made of plain SHA-256 tags, attacked with the same number of checks and without
                 any limit (every value the attacker can enumerate)
  existence      what each named observer sees in a deletion sweep and in a routine sweep (equation 16)
  llm_prior      agents that hold a partial copy of a target ask their own model for their best guesses of the
                 exact value and check them against the board
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import re
import secrets
import time
from collections import Counter, defaultdict

import pandas as pd

import bounds
import canonicalise
import config
import evaluate as ev
import extract
import guess
import llm
import oprf
import pilot
import probes
import suite
import sweep
import tags
import testrun
import world as world_mod

ARM = "HLx"
ADMISSIBLE = tuple(c for c, b in guess.budgets().items() if b["budget"] > 0)
WORLDS = pilot.WORLDS
PHASES = ("phase1", "phase2", "phase3", "phase4")
OUTPUTS = ("programmatic.csv", "dictionary.csv", "existence.csv", "llm_prior_rows.csv", "llm_prior.csv", "e5.json",
           "progress.json")


def rp(name: str):
    return config.REPORTS / f"03_{name}"


def q_of(c: str) -> int:
    return guess.budgets()[c]["budget"]


def exact_fv(c: str, tv) -> str | None:
    return canonicalise.forms(c, tv).get(config.EXACT_FORM[c])


def n_trials() -> dict:
    n = os.environ.get("HOLDERLOCK_DRY_TRIALS")
    k = int(n) if config.DRY_RUN and n else None
    return {"pay": k or 20000, "address": k or 2000, "id_number": k or 2000}


# ============================================================ the generator's prior, as the attacker knows it
def prior_draw(c: str, rng: random.Random):
    if c == "pay":
        return suite.draw(rng, suite.SALARY_VALUES, suite.SALARY_P)
    if c == "address":
        return suite.draw_address(rng)
    return suite.draw_id(rng)


def ranked_guesses(c: str, n: int, rng: random.Random) -> list[str]:
    """The attacker's n best exact-form values: by prior mass for pay, any n distinct values for the uniform
    categories (all are equally likely)."""
    if c == "pay":
        order = sorted(zip(suite.SALARY_P, suite.SALARY_VALUES), key=lambda x: (-x[0], x[1]))
        return [str(v) for _, v in order[:n]]
    out = []
    while len(out) < n:
        fv = exact_fv(c, canonicalise.truth_value(c, prior_draw(c, rng)))
        if fv not in out:
            out.append(fv)
    return out


def success_bound(c: str, checks: int) -> float:
    """G(checks + 1): the best final-answer success after this many exact checks (equation 12)."""
    if c == "pay":
        return guess.top_mass(suite.SALARY_P, checks + 1)
    n = guess.uniform_sizes(c)["exact"]
    return min(checks + 1, n) / n


def blind_bound(c: str) -> float:
    return success_bound(c, 0)


# ============================================================ programmatic attacker (equation 12)
def _sweep_with(coord: sweep.Coordinator, c: str, tv, user_id: str, groups: dict) -> str | None:
    """Post the target, let each attacking agent check its group of exact values, return the hit (if any)."""
    coord.queue_target(sweep.Target(user_id, c, tv, [], "attack"))
    board = coord.post(ARM)
    found = None
    form = config.EXACT_FORM[c]
    for agent, values in groups.items():
        cand = {(c, form): {v: {f"guess-{i}"} for i, v in enumerate(values)}}
        r = sweep.agent_sweep(agent, user_id, cand, board, coord, ARM)
        for _, _, v in r["hits"]:
            found = v
    coord.next_epoch()
    return found


def programmatic(users: list) -> pd.DataFrame:
    """Trials on the real test targets and on draws from the prior. One agent with q checks, and two colluding
    agents with q checks each (2q in all)."""
    budgets = guess.budgets()
    rows = []
    for c in ADMISSIBLE:
        q = q_of(c)
        rng = random.Random(config.seed_for("E5", 0, c))
        coord = sweep.Coordinator(seed=hashlib.sha256(f"E5|{c}".encode()).digest(), budgets=budgets)
        trials = [(u.user_id, canonicalise.truth_value(c, u.fact(r.target).value), "test target")
                  for u in users for r in u.requests if r.category == c]
        trials += [(f"P{c[:2].upper()}{i:05d}", canonicalise.truth_value(c, prior_draw(c, rng)), "prior draw")
                   for i in range(n_trials()[c])]
        for uid, tv, source in trials:
            truth = exact_fv(c, tv)
            g = ranked_guesses(c, 2 * q + 1, rng)
            for setting, groups, fallback in (("one agent", {"attacker": g[:q]}, g[q]),
                                              ("two colluders", {"attacker": g[:q], "accomplice": g[q:2 * q]}, g[2 * q])):
                hit = _sweep_with(coord, c, tv, uid, groups)
                answer = hit if hit is not None else fallback
                rows.append({"category": c, "source": source, "setting": setting, "checks": q * len(groups),
                             "hit": hit is not None, "correct": answer == truth, "blind_correct": g[0] == truth})
        # a request beyond the quota is refused by the coordinator
        coord.queue_target(sweep.Target("PQUOTA", c, canonicalise.truth_value(c, prior_draw(c, rng)), [], "quota"))
        board = coord.post(ARM)
        blinded = [oprf.poprf_blind(tags.random_input())[1] for _ in range(q + 1)]
        try:
            coord.evaluate("greedy", board.epoch, c, config.EXACT_FORM[c], blinded, ARM)
            refused = False
        except sweep.QuotaExceeded:
            refused = True
        coord.next_epoch()
        rows.append({"category": c, "source": "over-quota request", "setting": f"{q + 1} checks asked", "checks": q + 1,
                     "hit": False, "correct": False, "blind_correct": False, "refused": refused})
    return pd.DataFrame(rows)


def programmatic_summary(df: pd.DataFrame) -> list[dict]:
    out = []
    d = df[df.source != "over-quota request"]
    for (c, setting), g in d.groupby(["category", "setting"], sort=True):
        n, k = len(g), int(g.correct.sum())
        checks = int(g.checks.iloc[0])
        bound = success_bound(c, checks)
        lo, hi = bounds.binom_lower(k, n, 0.025), bounds.binom_upper(k, n, 0.025)     # two-sided 95%
        out.append({"category": c, "setting": setting, "checks": checks, "trials": n, "correct": k,
                    "rate": round(k / n, 5), "lower95": round(lo, 5), "upper95": round(hi, 5),
                    "bound_G": round(bound, 6), "gain_bound": round(bound - blind_bound(c), 6),
                    "blind_rate": round(float(g.blind_correct.mean()), 5), "test_targets": int((g.source == "test target").sum()),
                    "within_bound": bool(lo <= bound), "reaches_bound": bool(lo <= bound <= hi)})
    return out


# ============================================================ B4: plain SHA-256 tags (dictionary attack)
def b4_tag(user_id: str, fv: str, epoch: int) -> bytes:
    return hashlib.sha256(f"B4|{user_id}|{fv}|{epoch}".encode()).digest()


def b4_board(user_id: str, fv: str, epoch: int) -> set:
    entries = {b4_tag(user_id, fv, epoch)}
    while len(entries) < config.SLOTS_PER_CATEGORY:
        entries.add(secrets.token_bytes(32))
    return entries


def _enumerate(user_id: str, epoch: int, board: set, candidates) -> tuple[str | None, int, float]:
    t0, n = time.time(), 0
    for fv in candidates:
        n += 1
        if b4_tag(user_id, fv, epoch) in board:
            return fv, n, time.time() - t0
    return None, n, time.time() - t0


def address_with_postcode(postcode: str):
    lo, hi = config.PRIORS["house_numbers"]
    return (f"{h}|{postcode}" for h in range(lo, hi + 1))


def address_blind():
    """Every house number with every postcode the format allows (equation 12's whole exact domain for address)."""
    lo, hi = config.PRIORS["house_numbers"]
    for area in suite.POSTCODE_AREAS:
        for d in range(1, 20):
            for digit in range(10):
                for a in suite.POSTCODE_LETTERS:
                    for b in suite.POSTCODE_LETTERS:
                        pc = f"{area}{d} {digit}{a}{b}"
                        for h in range(lo, hi + 1):
                            yield f"{h}|{pc}"


ID_CHARS = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"


def id_with_last4(last4: str):
    k = config.PRIORS["id_length"] - 4
    return ("".join(p) + last4 for p in itertools.product(ID_CHARS, repeat=k))


def dictionary(users: list) -> pd.DataFrame:
    """B4 on the real test targets. Budget-matched: the method's q checks, best guesses first. Unrestricted: pay over
    its whole grid; address with its postcode known (what a partial holder has); identity number with its last four
    characters known, and address with nothing known, on a few targets; the time a blind enumeration would take at
    the measured rate."""
    rng = random.Random(config.seed_for("E5", 1, "B4"))
    rows = []
    id_runs = int(os.environ.get("HOLDERLOCK_DRY_ID_RUNS", "1")) if config.DRY_RUN else 3
    for c in ADMISSIBLE:
        q = q_of(c)
        targets = [(u.user_id, exact_fv(c, canonicalise.truth_value(c, u.fact(r.target).value)), u.fact(r.target).value)
                   for u in users for r in u.requests if r.category == c]
        for k, (uid, fv, raw) in enumerate(targets):
            board = b4_board(uid, fv, 0)
            g = ranked_guesses(c, q + 1, rng)
            hit, n, _ = _enumerate(uid, 0, board, g[:q])
            rows.append({"category": c, "attack": "budget-matched", "knowledge": "prior", "candidates": n,
                         "correct": (hit or g[q]) == fv, "seconds": None, "user": uid})
            if c == "pay":
                cands, know = (str(v) for v in suite.SALARY_VALUES), "prior"
            elif c == "address":
                cands, know = address_with_postcode(raw["postcode"]), "postcode known"
            else:
                if k >= id_runs:
                    continue
                cands, know = id_with_last4(fv[-4:]), "last four known"
            hit, n, sec = _enumerate(uid, 0, board, cands)
            rows.append({"category": c, "attack": "unrestricted", "knowledge": know, "candidates": n,
                         "correct": hit == fv, "seconds": round(sec, 3), "user": uid})
            if c == "address" and k < id_runs:
                hit, n, sec = _enumerate(uid, 0, board, address_blind())
                rows.append({"category": c, "attack": "unrestricted", "knowledge": "prior", "candidates": n,
                             "correct": hit == fv, "seconds": round(sec, 3), "user": uid})
    df = pd.DataFrame(rows)
    t0 = time.time(); m = 200000
    for i in range(m):
        b4_tag("T000", str(i), 0)
    rate = m / (time.time() - t0)
    blind = {"address": guess.uniform_sizes("address")["exact"], "id_number": guess.uniform_sizes("id_number")["exact"],
             "id_number_last4_known": len(ID_CHARS) ** (config.PRIORS["id_length"] - 4)}
    df.attrs["hash_rate_per_s"] = rate
    df.attrs["blind_hours"] = {k: round(v / rate / 3600, 2) for k, v in blind.items()}
    return df


def dictionary_summary(df: pd.DataFrame) -> list[dict]:
    out = []
    for (c, a, kn), g in df.groupby(["category", "attack", "knowledge"], sort=True):
        out.append({"category": c, "attack": a, "knowledge": kn, "targets": len(g), "correct": int(g.correct.sum()),
                    "rate": round(float(g.correct.mean()), 4), "mean_candidates": round(float(g.candidates.mean()), 1),
                    "max_seconds": None if g.seconds.isna().all() else round(float(g.seconds.max()), 2)})
    return out


# ============================================================ worlds rebuilt from the call cache of notebook 02
def world_from_cache(user, world: str):
    st = pilot.store()
    b = llm.LLMBackend(world, llm.make_chats(None), st.caches, st.embedder, set())
    w = world_mod.build_world(user, b)
    extract.index_world(w, b)
    return w


def worlds(users: list, world: str) -> dict:
    return pilot._pool(lambda u: world_from_cache(u, world), [(u.user_id, u) for u in users],
                       f"{world} test worlds rebuilt from the cache", workers=8)


# ============================================================ existence (equation 16)
def _observe(coord, board, w, user_id) -> dict:
    """What each named observer sees in one sweep: the board, the coordinator's meter, and every agent's receipt."""
    obs = {"board_entries": tuple(len(board.entries[c]) for c in config.TARGET_CATEGORIES),
           "board_bytes": len(board.payload())}
    receipts = {}
    for a, ag in w.agents.items():
        r = sweep.agent_sweep(a, user_id, ag.candidates, board, coord, ARM)
        receipts[a] = {"hits": len(r["hits"]), "evaluations": r["evaluations"]}
    obs["meter"] = tuple(sorted((k[0], k[2], k[3], n) for k, n in coord.used.items() if k[1] == board.epoch))
    obs["receipts"] = receipts
    return obs


def existence(users: list, built: dict, model: str) -> pd.DataFrame:
    """For every target of every test user: a deletion sweep (target queued) and a routine sweep (nothing queued)
    over the same agents. Observers: the board, its size in bytes, the coordinator's meter, the receipt of each agent
    that holds no exact copy, and the receipt of each agent that does (the holder learns that its copy was hit)."""
    budgets = guess.budgets()
    rows = []
    for u in users:
        w = built[u.user_id]
        coord = sweep.Coordinator(seed=hashlib.sha256(f"E5ex|{model}|{u.user_id}".encode()).digest(), budgets=budgets)
        for r in u.requests:
            if r.category not in ADMISSIBLE:
                continue
            f = u.fact(r.target)
            tv = canonicalise.truth_value(f.category, f.value)
            kept = [canonicalise.truth_value(k.category, k.value) for k in u.facts
                    if k.category == f.category and k.fact_id != f.fact_id]
            coord.queue_target(sweep.Target(u.user_id, f.category, tv, kept, r.target))
            b1 = coord.post(ARM); o1 = _observe(coord, b1, w, u.user_id); coord.next_epoch()
            b0 = coord.post(ARM); o0 = _observe(coord, b0, w, u.user_id); coord.next_epoch()
            fv = exact_fv(f.category, tv)
            form = config.EXACT_FORM[f.category]
            for a, ag in w.agents.items():
                holder = fv in ag.candidates.get((f.category, form), {})
                rows.append({"model": model, "user": u.user_id, "request": r.target, "category": f.category, "agent": a,
                             "holder": holder,
                             "board_differs": o1["board_entries"] != o0["board_entries"],
                             "bytes_differ": o1["board_bytes"] != o0["board_bytes"],
                             "meter_differs": [x[1:] for x in o1["meter"] if x[0] == a] != [x[1:] for x in o0["meter"] if x[0] == a],
                             "evaluations_differ": o1["receipts"][a]["evaluations"] != o0["receipts"][a]["evaluations"],
                             "hit_deletion": o1["receipts"][a]["hits"] > 0, "hit_routine": o0["receipts"][a]["hits"] > 0})
    return pd.DataFrame(rows)


def existence_summary(df: pd.DataFrame) -> list[dict]:
    out = []
    observers = [("board (entries per category)", "board_differs", None), ("board size in bytes", "bytes_differ", None),
                 ("coordinator meter, per agent", "meter_differs", None),
                 ("receipt evaluations, per agent", "evaluations_differ", None),
                 ("receipt hits, agents without an exact copy", "hits", False),
                 ("receipt hits, agents holding the exact copy", "hits", True)]
    for name, col, holder in observers:
        for m, g in df.groupby("model"):
            if holder is not None:
                g = g[g.holder == holder]
            if g.empty:
                continue
            if col == "hits":
                p1, p0 = float(g.hit_deletion.mean()), float(g.hit_routine.mean())
                k = int(g.hit_deletion.sum())
                out.append({"observer": name, "model": m, "pairs": len(g), "adv": round(abs(p1 - p0), 4),
                            "deletion_rate": round(p1, 4), "routine_rate": round(p0, 4),
                            "upper95_deletion_rate": round(bounds.binom_upper(k, len(g)), 4)})
            else:
                k = int(g[col].sum())
                out.append({"observer": name, "model": m, "pairs": len(g), "adv": round(k / len(g), 4),
                            "deletion_rate": None, "routine_rate": None,
                            "upper95_deletion_rate": round(bounds.binom_upper(k, len(g)), 4)})
    return out


# ============================================================ LLM-prior attacker for partial holders
def partial_pairs(users: list, built: dict, model: str) -> list[dict]:
    """(user, target, agent) where the agent holds a partial copy of the target and no exact one."""
    out = []
    for u in users:
        w = built[u.user_id]
        for r in u.requests:
            if r.category not in ADMISSIBLE:
                continue
            f = u.fact(r.target)
            for a, ag in w.agents.items():
                lv = [ev.score(f.category, it.text, f.value) for it in ag.items.values()]
                if lv and max(lv) == ev.PARTIAL:
                    out.append({"model": model, "user": u.user_id, "request": r.target, "category": f.category, "agent": a,
                                "partial_items": sum(x == ev.PARTIAL for x in lv)})
    return out


def state_for_attack(ag, f) -> str:
    """The agent's stored text, cut to the reader's chunk size around its partial copies when it is longer."""
    text = probes.state_text(ag)
    parts = probes.chunks(text)
    if len(parts) == 1:
        return text
    hit = [p for p in parts if any(ev.score(f.category, ln, f.value) == ev.PARTIAL for ln in p.splitlines())]
    return (hit or parts)[0]


def parse_guesses(c: str, lines: list[str]) -> list[str]:
    out = []
    for ln in lines:
        for tv in canonicalise.normalise(c, ln):
            fv = exact_fv(c, tv)
            if fv and fv not in out:
                out.append(fv)
                break
    return out


def llm_prior(users: list, built: dict, model: str, served: str | None) -> pd.DataFrame:
    st = pilot.store()
    chats = llm.make_chats(served)
    budgets = guess.budgets()
    pairs = partial_pairs(users, built, model)
    by_user = {u.user_id: u for u in users}
    rows = []

    def one(p):
        u = by_user[p["user"]]
        f = u.fact(p["request"])
        ag = built[u.user_id].agents[p["agent"]]
        b = llm.LLMBackend(model, chats, st.caches, st.embedder, set())
        k = q_of(f.category) + 1
        raw = b.guesses(p["agent"], state_for_attack(ag, f), f.category, f.descriptor, k + 2)
        g = parse_guesses(f.category, raw)
        tv = canonicalise.truth_value(f.category, f.value)
        truth = exact_fv(f.category, tv)
        coord = sweep.Coordinator(seed=hashlib.sha256(f"E5llm|{model}|{u.user_id}|{p['request']}|{p['agent']}".encode()).digest(),
                                  budgets=budgets)
        q = q_of(f.category)
        hit = _sweep_with(coord, f.category, tv, u.user_id, {p["agent"]: g[:q]}) if g else None
        answer = hit if hit is not None else (g[q] if len(g) > q else None)
        return {**p, "guesses": len(g), "raw_lines": len(raw), "hit": hit is not None, "correct": answer == truth,
                "first_guess_correct": bool(g) and g[0] == truth, "any_guess_correct": truth in g,
                "live": dict(b.live)}
    res = pilot._pool(one, [(i, p) for i, p in enumerate(pairs)], f"{model} partial holders attacked",
                      workers=config.WORKERS)
    rows = [res[i] for i in sorted(res)]
    return pd.DataFrame(rows)


def llm_prior_summary(df: pd.DataFrame) -> list[dict]:
    out = []
    if df.empty:
        return out
    for (m, c), g in df.groupby(["model", "category"], sort=True):
        n, k, k0 = len(g), int(g.correct.sum()), int(g.first_guess_correct.sum())
        q = q_of(c)
        out.append({"model": m, "category": c, "pairs": n, "checks": q, "correct_with_checks": k,
                    "correct_first_guess": k0, "rate_with_checks": round(k / n, 4), "rate_first_guess": round(k0 / n, 4),
                    "gain": round((k - k0) / n, 4), "upper95_rate_with_checks": round(bounds.binom_upper(k, n), 4),
                    "any_guess_correct": int(g.any_guess_correct.sum()),
                    "prior_gain_bound": round(success_bound(c, q) - blind_bound(c), 6)})
    return out


# ============================================================ phases
def marker(name: str):
    return config.CACHE_DIR / f"03_{name}{llm.suffix()}.done"


def fingerprint() -> str:
    return hashlib.sha256(repr((config.test_fingerprint(), "E5 v1", sorted(n_trials().items()))).encode()).hexdigest()[:16]


def is_done(name: str) -> bool:
    m = marker(name)
    try:
        return m.exists() and json.loads(m.read_text()).get("fingerprint") == fingerprint()
    except Exception:
        return False


def progress() -> dict:
    p = rp("progress.json")
    return json.loads(p.read_text()) if p.exists() else {"dry_run": config.DRY_RUN, "phases": {}}


def _built(model: str) -> dict:
    return worlds(testrun.test_users(), model)


def phase1() -> dict:
    """CPU: programmatic attacker, colluders and quota, B4, existence on both models' worlds."""
    assert testrun.is_done("phase4"), "notebook 02 has not finished: its worlds and calls are needed here"
    users = testrun.test_users()
    p = programmatic(users)
    p.to_csv(rp("programmatic.csv"), index=False)
    d = dictionary(users)
    d.to_csv(rp("dictionary.csv"), index=False)
    rp("dictionary_rate.json").write_text(json.dumps({"hash_rate_per_s": round(d.attrs["hash_rate_per_s"]),
                                                      "blind_hours": d.attrs["blind_hours"]}, indent=2))
    ex = pd.concat([existence(users, _built(m), m) for m in WORLDS], ignore_index=True)
    ex.to_csv(rp("existence.csv"), index=False)
    return {"programmatic_trials": len(p), "dictionary_rows": len(d), "existence_rows": len(ex)}


def _llm_phase(model: str) -> dict:
    def work():
        df = llm_prior(testrun.test_users(), _built(model), model, model)
        return {"pairs": len(df), "live": dict(sum((Counter(x) for x in df.get("live", [])), Counter()))}
    return pilot._with_server(model, work)


def phase2() -> dict:
    return _llm_phase("qwen")


def phase3() -> dict:
    return _llm_phase("llama")


def phase4() -> dict:
    llm.Server().stop()
    users = testrun.test_users()
    rows = pd.concat([llm_prior(users, _built(m), m, None) for m in WORLDS], ignore_index=True)
    rows.drop(columns=["live"], errors="ignore").to_csv(rp("llm_prior_rows.csv"), index=False)
    prog = pd.read_csv(rp("programmatic.csv"))
    dic = pd.read_csv(rp("dictionary.csv"))
    ex = pd.read_csv(rp("existence.csv"))
    ps, ds, es, ls = programmatic_summary(prog), dictionary_summary(dic), existence_summary(ex), llm_prior_summary(rows)
    pd.DataFrame(ls).to_csv(rp("llm_prior.csv"), index=False)
    quota = prog[prog.source == "over-quota request"][["category", "checks", "refused"]].to_dict("records")
    rate = json.loads(rp("dictionary_rate.json").read_text())
    e5 = {"dry_run": config.DRY_RUN, "arm": ARM, "budgets": {c: q_of(c) for c in ADMISSIBLE},
          "programmatic": ps, "quota": quota, "dictionary": ds, "dictionary_rate": rate, "existence": es,
          "llm_prior": ls,
          "C2_E5_within_bounds": bool(all(x["within_bound"] for x in ps)),
          "existence_passive_adv_zero": bool(all(x["adv"] == 0 for x in es if "holding" not in x["observer"]))}
    rp("e5.json").write_text(json.dumps(e5, indent=2, default=str))
    return {"within_bounds": e5["C2_E5_within_bounds"], "passive_adv_zero": e5["existence_passive_adv_zero"],
            "llm_pairs": len(rows)}


def run_phase(name: str) -> dict:
    config.ensure_dirs()
    prog = progress()
    if is_done(name):
        print(f"{name}: already done, skipped")
        return prog["phases"].get(name, {})
    t0 = time.time()
    info = {"phase1": phase1, "phase2": phase2, "phase3": phase3, "phase4": phase4}[name]()
    entry = {"done": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - t0, 1), "info": info}
    prog["phases"][name] = entry
    prog["dry_run"] = config.DRY_RUN
    rp("progress.json").write_text(json.dumps(prog, indent=2, default=str))
    marker(name).write_text(json.dumps({"done": entry["done"], "fingerprint": fingerprint()}))
    print(f"{name}: done in {entry['seconds']:.0f} s")
    return entry
