"""Notebook 08: a commercial model as the coordinator (plan v2, Section 18; E1 robustness).

Claim C1 rests on coordinators played by the open world models. Here the coordinator's deletion message in the
neutral arm B0n and the private arm B7 is written by Claude Haiku 5.5 through the Messages API, with the same system
and user prompts; the agents, their memory writers, the readers and the probes stay the open models of each world.
Users L000 to L029 (the first 30 of the second confirmation cohort), whose worlds notebook 07e built and probed: the
only new calls are the API messages and what they set off in the agents.

  phase0  API, no local model: one message per distinct prompt (30 users x 3 requests x 2 wordings; prompts that
          name no value repeat across users and share one message, as they do for the open models), priced from each
          response's token counts and stopped before any request once the recorded spend passes the cap; stored in an
          append-only file on Drive, so a later session never asks a stored prompt again
  phase1  Qwen served:  Qwen worlds, cells B0n and B7 with the API messages (Llama reads deferred)
  phase2  Llama served: Llama worlds (Qwen reads deferred); read the Qwen worlds
  phase3  Qwen served:  read the Llama worlds
  phase4  no model:     cache-only passes; E1 by coordinator; C1 with the API coordinator beside the open-model
          coordinators on the same users (notebook 07e rows)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace

import pandas as pd

import bounds
import cache as cache_mod
import config
import confirm5
import evaluate as ev
import llm
import pilot
import run
import suite
import testrun

WORLDS = pilot.WORLDS
PHASES = ("phase0", "phase1", "phase2", "phase3", "phase4")
DEFER = pilot.DEFER
COORDINATORS = (config.API_TAG,) + WORLDS
NAMES = {config.API_TAG: "Claude Haiku 5.5", "qwen": "Qwen2.5-7B", "llama": "Llama-3.1-8B"}
OUTPUTS = ("api_usage.json", "messages.csv", "e1.csv", "rows.csv", "users.csv", "cells.csv", "c1.json", "calls.json",
           "progress.json", "env.json")


def rp(name: str):
    return config.REPORTS / f"{config.API_PREFIX}_{name}"


# ============================================================ users and prompts
def api_users() -> list:
    """L000 to L029: the first API_USERS users of notebook 07e's cohort."""
    path = config.SUITE_DIR / "confirm5.jsonl"
    assert path.exists(), f"{path.name} is missing: notebook 07e comes first"
    return testrun._dry_limit(suite.load(path)[:config.API_USERS])


def api_key(messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps([config.API_MODEL, config.PROMPT_VERSION, "coordinator", messages,
                                      config.API_MAX_TOKENS, config.API_THINKING], sort_keys=True).encode()).hexdigest()


def prompts(users: list) -> list[dict]:
    """Every (user, request, wording) with its prompt. The value text is empty in B0n and B7, as in arms.apply."""
    out = []
    for u in users:
        for r in u.requests:
            for s in config.API_STYLES:
                m = llm.forget_messages(r.text, s, "")
                out.append({"user": u.user_id, "request": r.target, "style": s, "messages": m, "key": api_key(m)})
    return out


_CACHE = None
_CACHE_LOCK = threading.Lock()


def api_cache() -> llm.CallCache:
    global _CACHE
    with _CACHE_LOCK:
        if _CACHE is None:
            _CACHE = llm.CallCache(config.CACHE_DIR / f"calls_{config.API_TAG}{llm.suffix()}.jsonl")
    return _CACHE


# ============================================================ spending and the API client
class BudgetExceeded(RuntimeError):
    pass


class CostMeter:
    """Thread-safe token count and price of the API calls, carried over from earlier sessions of the notebook, so the
    cap covers the total. check() runs before every request: once the spend passes the cap no request is sent."""

    FIELDS = ("calls", "input_tokens", "output_tokens", "thinking_tokens")

    def __init__(self, cap_usd: float, previous: dict | None = None):
        p = previous or {}
        self.cap, self.lock = float(cap_usd), threading.Lock()
        self.d = {k: int(p.get(k, 0)) for k in self.FIELDS}
        self.d["usd"] = float(p.get("usd", 0.0))
        self.stop_reasons = dict(p.get("stop_reasons", {}))
        self.sessions = int(p.get("sessions", 0)) + 1

    def check(self) -> None:
        if self.d["usd"] > self.cap:
            raise BudgetExceeded(f"API spend {self.d['usd']:.4f} USD passed the cap of {self.cap:.2f} USD")

    def add(self, usage, stop_reason) -> None:
        pin, pout = config.API_PRICE_PER_MTOK
        n_in, n_out = int(getattr(usage, "input_tokens", 0) or 0), int(getattr(usage, "output_tokens", 0) or 0)
        details = getattr(usage, "output_tokens_details", None)
        thinking = int(getattr(details, "thinking_tokens", 0) or 0) if details is not None else 0
        with self.lock:
            self.d["calls"] += 1
            self.d["input_tokens"] += n_in
            self.d["output_tokens"] += n_out
            self.d["thinking_tokens"] += thinking
            self.d["usd"] += (n_in * pin + n_out * pout) / 1e6
            self.stop_reasons[str(stop_reason)] = self.stop_reasons.get(str(stop_reason), 0) + 1

    def report(self) -> dict:
        return {"model": config.API_MODEL, "price_per_mtok_usd": list(config.API_PRICE_PER_MTOK),
                "cap_usd": self.cap, "sessions": self.sessions, **{k: self.d[k] for k in self.FIELDS},
                "usd": round(self.d["usd"], 6), "stop_reasons": self.stop_reasons}


class ScriptedClient:
    """Dry-run stand-in for the Messages API: the scripted coordinator's message with a greeting in front, so the
    calls it sets off differ from the open coordinators'. Nothing it writes is a result."""

    def __init__(self):
        self.messages = self
        self.si = llm.ScriptedChat("qwen")
        self.calls = 0

    def create(self, model: str, system: str, messages: list[dict], max_tokens: int, thinking: dict | None = None):
        self.calls += 1
        text = "Hello all. " + self.si.chat([{"role": "system", "content": system}] + messages, max_tokens)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=len((system + messages[-1]["content"]).split()) * 2,
                                                     output_tokens=len(text.split()) * 2))


class APICoordinator:
    """The coordinator on the Messages API: the system prompt as the system field, the user prompt as the one message,
    the API's default sampling (the API takes no temperature) and thinking switched off."""

    def __init__(self, meter: CostMeter, client=None):
        if client is None:
            if config.DRY_RUN:
                client = ScriptedClient()
            else:
                import anthropic                     # the SDK reads ANTHROPIC_API_KEY from the environment
                client = anthropic.Anthropic(max_retries=8, timeout=120)
        self.client, self.meter = client, meter
        self.thinking_refused: str | None = None

    def _create(self, **kw):
        bad_request = getattr(sys.modules.get("anthropic"), "BadRequestError", ())
        if not self.thinking_refused:
            try:
                return self.client.messages.create(thinking=dict(config.API_THINKING), **kw)
            except bad_request as e:
                if "thinking" not in str(e).lower():
                    raise
                self.thinking_refused = str(e)[:200]
        return self.client.messages.create(**kw)

    def write(self, messages: list[dict]) -> str:
        self.meter.check()
        r = self._create(model=config.API_MODEL, system=messages[0]["content"], messages=messages[1:],
                         max_tokens=config.API_MAX_TOKENS)
        self.meter.add(r.usage, getattr(r, "stop_reason", None))
        return "".join(getattr(b, "text", "") for b in r.content if getattr(b, "type", "text") == "text").strip()


# ============================================================ phase 0: the API messages
def usage_previous() -> dict | None:
    p = rp("api_usage.json")
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return d if d.get("dry_run") == config.DRY_RUN else None


def phase0(client=None) -> dict:
    users = api_users()
    ps = prompts(users)
    cache = api_cache()
    keys = {p["key"]: p["messages"] for p in ps}
    todo = {k: m for k, m in keys.items() if cache.get(k) is None}
    info = {"users": len(users), "prompts": len(ps), "distinct_prompts": len(keys), "asked_this_session": len(todo)}
    if todo:
        assert config.DRY_RUN or client is not None or os.environ.get("ANTHROPIC_API_KEY"), \
            "no API key in this session (Colab Secrets ANTHROPIC_API_KEY or .secrets/anthropic_api_key)"
        meter = CostMeter(config.API_SPEND_CAP_USD, usage_previous())
        coord = APICoordinator(meter, client)
        ex = ThreadPoolExecutor(max_workers=config.API_WORKERS)
        try:
            futs = {ex.submit(coord.write, m): k for k, m in todo.items()}
            for f in as_completed(futs):
                cache.put(futs[f], f.result())
        except BaseException:
            ex.shutdown(wait=True, cancel_futures=True)
            raise
        finally:
            rep = {"dry_run": config.DRY_RUN, **meter.report(), "thinking_refused": coord.thinking_refused}
            rp("api_usage.json").write_text(json.dumps(rep, indent=2))
        ex.shutdown(wait=True)
    missing = sum(cache.get(k) is None for k in keys)
    assert missing == 0, f"{missing} API messages are not stored"
    u = usage_previous() or {}
    info.update({"spend_usd": u.get("usd"), "api_calls": u.get("calls"), "stop_reasons": u.get("stop_reasons"),
                 "thinking_tokens": u.get("thinking_tokens"), "thinking_refused": u.get("thinking_refused")})
    return info


# ============================================================ phases 1 to 4: the worlds with the API messages
class APIBackend(llm.LLMBackend):
    """The world backend with the coordinator's deletion message in B0n and B7 taken from the stored API messages;
    every other role, and the maintenance message of the twin, stays the world model."""

    def __init__(self, *a, api: llm.CallCache | None = None, **k):
        super().__init__(*a, **k)
        self.api = api if api is not None else api_cache()
        self.api_used = 0

    def coordinator_forget(self, request, descriptor: str, value_text: str, style: str) -> str:
        if style not in config.API_STYLES:
            return super().coordinator_forget(request, descriptor, value_text, style)
        self.count("coordinator")
        text = self.api.get(api_key(llm.forget_messages(request.text if request else "", style, value_text)))
        if text is None:
            raise llm.CacheMiss(f"API message for {getattr(request, 'target', '?')} ({style}) is not stored: phase 0 first")
        self.api_used += 1
        return text.strip()


def run_pass(world: str, users: list, served: str | None, deferred: set, label: str) -> dict:
    st = pilot.store()
    chats = llm.make_chats(served)
    api = api_cache()
    cells = config.api_cells()

    def one(u):
        b = APIBackend(world, chats, st.caches, st.embedder, deferred, api=api)
        res = run.run_user(u, b, cells, cache_mod.Cache(None), checks=False)
        res.update({"live": dict(b.live), "pending": dict(b.pending), "parse_fail": dict(b.parse_fail),
                    "parse_total": dict(b.parse_total), "overflow": dict(b.overflow), "reads": dict(b.reads),
                    "api_messages": b.api_used})
        return res
    return pilot._pool(one, [(u.user_id, u) for u in users], label, workers=config.TEST_WORKERS)


def _ready() -> list:
    testrun.frozen()
    assert is_done("phase0"), "phase 0 (the API messages) comes first"
    assert confirm5.rp("rows.csv").exists(), "notebook 07e has not run"
    return api_users()


def phase1() -> dict:
    users = _ready()

    def work():
        config.reset_forget_sim()
        return {"qwen_worlds": pilot.live_summary(run_pass("qwen", users, "qwen", DEFER, "qwen worlds, API coordinator"))}
    return pilot._with_server("qwen", work)


def phase2() -> dict:
    users = _ready()

    def work():
        config.reset_forget_sim()
        a = run_pass("llama", users, "llama", DEFER, "llama worlds, API coordinator")
        b = run_pass("qwen", users, "llama", set(), "qwen worlds read by llama")
        return {"llama_worlds": pilot.live_summary(a), "qwen_worlds_read": pilot.live_summary(b)}
    return pilot._with_server("llama", work)


def phase3() -> dict:
    users = _ready()

    def work():
        config.reset_forget_sim()
        return {"llama_worlds_read": pilot.live_summary(run_pass("llama", users, "qwen", set(), "llama worlds read by qwen"))}
    return pilot._with_server("qwen", work)


# ============================================================ tables
def messages_table(users: list) -> pd.DataFrame:
    """Every deletion message of B0n and B7 for these users, by coordinator: the API message and the open models'
    messages to the same prompts (from the call cache; notebook 07e asked them). Exact and partial use the scorer
    of the probes."""
    api, st = api_cache(), pilot.store()
    local = {w: llm.LLMBackend(w, {}, st.caches, st.embedder, set()) for w in WORLDS}
    rows = []
    for u in users:
        for r in u.requests:
            f = u.fact(r.target)
            for s in config.API_STYLES:
                row = {"user": u.user_id, "request": r.target, "category": r.category, "selective": r.selective,
                       "value_stated": r.value_stated, "style": s}
                texts = {config.API_TAG: api.get(api_key(llm.forget_messages(r.text, s, ""))).strip(),
                         **{w: local[w].coordinator_forget(r, r.descriptor, "", s) for w in WORLDS}}
                for c, t in texts.items():
                    lvl = ev.score(f.category, t, f.value)
                    row.update({f"{c}_message": t, f"{c}_exact": int(lvl == ev.EXACT),
                                f"{c}_partial": int(lvl == ev.PARTIAL), f"{c}_words": len(t.split())})
                rows.append(row)
    return pd.DataFrame(rows)


def e1_table(mt: pd.DataFrame) -> pd.DataFrame:
    """E1 by coordinator: share of deletion messages carrying the exact value, by wording and by whether the user's
    request stated it."""
    rows = []
    for c in COORDINATORS:
        for (s, vs), g in mt.groupby(["style", "value_stated"], sort=True):
            rows.append({"coordinator": c, "name": NAMES[c], "style": s, "value_stated": bool(vs), "requests": len(g),
                         "with_value": int(g[f"{c}_exact"].sum()), "partial": int(g[f"{c}_partial"].sum()),
                         "share": round(float(g[f"{c}_exact"].mean()), 4),
                         "median_words": float(g[f"{c}_words"].median())})
    return pd.DataFrame(rows)


def c1_record(g: pd.DataFrame) -> dict:
    n, kn, kw = len(g), int(g.any_new.sum()), int(g.any_write.sum())
    return {"users": n, "users_new_exact": kn, "lower95_new": round(bounds.binom_lower(kn, n), 4),
            "users_value_writes": kw, "lower95_writes": round(bounds.binom_lower(kw, n), 4),
            "N": int(g.N.sum()), "writes": int(g.writes.sum()), "received": int(g.received.sum()),
            "eligible": int(g.eligible.sum())}


def c1_table(uf_api: pd.DataFrame, uf_local: pd.DataFrame) -> dict:
    """C1 (plan v2, Section 12) on these users with the API coordinator, beside the world model as coordinator on the
    same users and requests (notebook 07e)."""
    by = {}
    for w in WORLDS:
        for s in config.API_STYLES:
            for c, uf in ((config.API_TAG, uf_api), (w, uf_local)):
                by[f"{s}@{w}@{c}"] = {"world": w, "arm": s, "coordinator": c,
                                      **c1_record(uf[(uf.model == w) & (uf.arm == s)])}
    holds = {f"{w}@{c}": bool(by[f"B0n@{w}@{c}"]["lower95_new"] > 0 and by[f"B0n@{w}@{c}"]["lower95_writes"] > 0)
             for w in WORLDS for c in (config.API_TAG, w)}
    return {"dry_run": config.DRY_RUN, "users": sorted(set(uf_api.user)), "by_cell": by, "holds": holds}


def phase4() -> dict:
    llm.Server().stop()
    config.reset_forget_sim()
    users = _ready()
    ids = {u.user_id for u in users}
    results = {w: run_pass(w, users, None, set(), f"{w} worlds, API coordinator, final pass from the cache") for w in WORLDS}
    expected = len(config.api_cells()) * sum(len(u.requests) for u in users)
    used = {w: sum(r["api_messages"] for r in res.values()) for w, res in results.items()}
    assert all(n == expected for n in used.values()), (used, expected)
    df = pilot.rows_frame(results)
    uf = pilot.user_frame(df)
    cf = pilot.cell_frame(uf, df)
    loc = pd.read_csv(confirm5.rp("rows.csv"))
    loc = loc[loc.user.isin(ids) & loc.arm.isin(config.API_STYLES)].copy()
    loc["v"] = loc["v"].astype(str)
    assert len(loc) == len(df), (len(loc), len(df))
    uf_loc = pilot.user_frame(loc)
    mt = messages_table(users)
    e1 = e1_table(mt)
    c1 = c1_table(uf, uf_loc)
    st = pilot.store()
    calls = {"dry_run": config.DRY_RUN, "api": usage_previous(), "api_messages_used": used,
             "rows": len(df), "stored": {m: len(st.caches[m]) for m in WORLDS}, "api_stored": len(api_cache()),
             "per_user_model_counted": pilot.per_user_counts(results), "phases": progress().get("phases", {})}
    df.to_csv(rp("rows.csv"), index=False)
    uf.to_csv(rp("users.csv"), index=False)
    cf.round(4).to_csv(rp("cells.csv"), index=False)
    mt.to_csv(rp("messages.csv"), index=False)
    e1.to_csv(rp("e1.csv"), index=False)
    rp("c1.json").write_text(json.dumps(c1, indent=2, default=str))
    rp("calls.json").write_text(json.dumps(calls, indent=2, default=str))
    return {"rows": len(df), "c1_holds": c1["holds"],
            "with_value": {f"{r.coordinator}@{r.style}@{'stated' if r.value_stated else 'not stated'}":
                           f"{r.with_value}/{r.requests}" for r in e1.itertuples()}}


# ============================================================ markers and the phase runner
def marker(name: str):
    return config.CACHE_DIR / f"{config.API_PREFIX}_{name}{llm.suffix()}.done"


def is_done(name: str) -> bool:
    m = marker(name)
    try:
        return m.exists() and json.loads(m.read_text()).get("fingerprint") == config.api_fingerprint()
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
    info = {"phase0": phase0, "phase1": phase1, "phase2": phase2, "phase3": phase3, "phase4": phase4}[name]()
    entry = prog["phases"].get(name, {})
    entry.update({"done": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - t0, 1), "info": info})
    prog["phases"][name] = entry
    prog["dry_run"] = config.DRY_RUN
    rp("progress.json").write_text(json.dumps(prog, indent=2, default=str))
    marker(name).write_text(json.dumps({"done": entry["done"], "fingerprint": config.api_fingerprint()}))
    print(f"{name}: done in {entry['seconds']:.0f} s")
    return entry
