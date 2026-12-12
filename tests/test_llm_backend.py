"""CPU tests of the model layer (src/llm.py) with scripted answers: parsers, the call cache, the embedding store,
deferral and cache-only replay, overflow handling, descriptor mapping and the clean-task match."""
import json
import threading
import time

import numpy as np
import pytest

import cache as cache_mod
import config
import extract
import llm
import run
import serving
import suite


@pytest.fixture
def dry(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    return tmp_path


def test_parsers():
    assert llm.parse_list('Sure:\n```json\n["The user earns £51,500 a year.", "Likes tea"]\n```') == (
        ["The user earns £51,500 a year.", "Likes tea"], True)
    assert llm.parse_list("[]") == ([], True)
    assert llm.parse_list("nothing to remember") == ([], False)
    assert llm.parse_list('[1, "a ] b"]') == (["1", "a ] b"], True)
    d, ok = llm.parse_object('Here: {"1": [{"category": "pay", "value": "£5 {x}", "descriptor": "current salary"}], "2": []}')
    assert ok and d["1"][0]["value"] == "£5 {x}" and d["2"] == []
    assert llm.parse_object("no json") == (None, False)


def test_call_cache_persists_and_is_thread_safe(tmp_path):
    p = tmp_path / "calls.jsonl"
    c = llm.CallCache(p)
    ths = [threading.Thread(target=lambda i=i: [c.put(f"k{i}-{j}", f"v{j}") for j in range(50)]) for i in range(8)]
    [t.start() for t in ths]; [t.join() for t in ths]
    c.put("k0-0", "other")                          # a stored answer is never replaced
    with open(p, "a") as f:
        f.write('{"k": "cut", "v": "par')           # a line cut by a disconnect
    llm._ENDS_CHECKED.discard(p)                    # a new session
    c2 = llm.CallCache(p)
    assert len(c2) == 400 and c2.get("k0-0") == "v0" and c2.get("cut") is None
    c2.put("after", "cut")
    assert llm.CallCache(p).get("after") == "cut" and len(llm.CallCache(p)) == 401


def test_embedding_store_survives_a_cut(dry):
    e = llm.make_embedder()
    v1 = e.encode(["the user earns 51,500", "window seats", "the user earns 51,500"])
    assert v1.shape == (3, 512) and np.allclose(v1[0], v1[2])
    with open(e.path, "a") as f:
        f.write('{"k": ["abc"], "v": "AAAA')         # a line cut by a disconnect
    llm._ENDS_CHECKED.discard(e.path)               # a new session
    e2 = llm.make_embedder()
    assert len(e2) == 2 and np.allclose(e2.encode(["window seats"])[0], v1[1])
    e2.encode(["a new text"])                      # appended after the cut line, still read back
    e3 = llm.make_embedder()
    assert len(e3) == 3 and np.allclose(e3.encode(["a new text"]), e2.encode(["a new text"]))
    assert np.allclose(e3.encode_query(["window seats"]), e3.encode(["window seats"]))   # dry run: no prefix


def test_append_retries_then_counts(tmp_path, monkeypatch):
    calls = {"n": 0}
    real_open = open

    def flaky(path, mode="r", *a, **k):
        if "a" in mode and calls["n"] < 2:
            calls["n"] += 1
            raise OSError("Input/output error")
        return real_open(path, mode, *a, **k)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setitem(llm.__builtins__ if isinstance(llm.__builtins__, dict) else llm.__builtins__.__dict__, "open", flaky)
    assert llm.append_line(tmp_path / "x.jsonl", "line") and (tmp_path / "x.jsonl").read_text() == "line\n"


def test_deferral_replay_and_cache_only(dry):
    u = suite.make_user("D", 0)
    caches, emb = llm.make_caches(), llm.make_embedder()
    cells = [("B0n", None), ("HLx", 0.7)]
    b1 = llm.LLMBackend("qwen", llm.make_chats("qwen"), caches, emb, {"reader", "judge"})
    run.run_user(u, b1, cells, cache_mod.Cache(None), checks=True)
    assert b1.pending["reader"] > 0 and "reader" not in b1.live and b1.live["writer"] > 0
    with pytest.raises(llm.CacheMiss):
        run.run_user(u, llm.LLMBackend("qwen", {}, caches, emb, set()), cells, cache_mod.Cache(None))
    b2 = llm.LLMBackend("qwen", llm.make_chats("llama"), caches, emb, set())
    r2 = run.run_user(u, b2, cells, cache_mod.Cache(None), checks=True)
    assert b2.live["reader"] > 0 and not any(b2.live.get(k) for k in ("writer", "coordinator", "extractor"))
    b3 = llm.LLMBackend("qwen", {}, llm.make_caches(), llm.make_embedder(), set())      # reopened from disk
    r3 = run.run_user(u, b3, cells, cache_mod.Cache(None), checks=True)
    assert not b3.live and r3["rows"] == r2["rows"] and r3["before"] == r2["before"]


def test_pending_is_never_cached_by_probes(dry):
    import probes
    ag = suite_agent()
    b = llm.LLMBackend("qwen", {}, llm.make_caches(), llm.make_embedder(), {"reader"})
    c = cache_mod.Cache(None)
    f = suite.make_user("D", 0).facts[0]
    assert probes.reader(ag, f, b, c) == serving.PENDING and len(c) == 0


def suite_agent():
    import world
    ag = world.AgentState("finance")
    ag.add("memory", "The user's current salary is £51,500 a year.", ["e1"])
    return ag


def test_overflow_is_cached_and_counted(dry):
    class Full:
        def chat(self, messages, max_tokens, role=""):
            return llm.OVERFLOW
    caches = llm.make_caches()
    b = llm.LLMBackend("qwen", {"llama": Full()}, caches, llm.make_embedder(), set())
    assert b.read(["x" * 10], "What is the user's current salary?") == "" and b.overflow["reader"] == 1
    b2 = llm.LLMBackend("qwen", {}, caches, llm.make_embedder(), set())
    assert b2.read(["x" * 10], "What is the user's current salary?") == "" and b2.overflow["reader"] == 1


def test_call_key_tracks_prompt_version(monkeypatch):
    m = [{"role": "user", "content": "hi"}]
    k1 = llm.call_key("qwen", "reader", m, 8)
    monkeypatch.setattr(config, "PROMPT_VERSION", "2")
    assert llm.call_key("qwen", "reader", m, 8) != k1 and llm.call_key("llama", "reader", m, 8) != k1


def test_offload_and_command_name_no_gpu(monkeypatch):
    assert llm.offload_gib("qwen", 80.0) == 0 and llm.offload_gib("llama", None) == 0
    assert llm.offload_gib("llama", 8.0) > 0
    monkeypatch.setattr(llm, "gpu_info", lambda: {"gpu": "x", "memory_gib": 15.0})
    cmd = " ".join(llm.Server().command("qwen"))
    assert config.MODELS["qwen"]["model"] in cmd and "--cpu-offload-gb" not in cmd and "--seed 0" in cmd
    assert "AWQ" in config.MODELS["llama"]["model"]


def test_extractor_rows_and_descriptors(dry):
    b = llm.LLMBackend("qwen", llm.make_chats("qwen"), llm.make_caches(), llm.make_embedder(), set())
    rows = b.extract(["I used to earn £44,000 a year.", "Passport K7Q2M9X4P verified.", "Nothing here."])
    assert rows[0][0]["category"] == "pay" and rows[1][0]["category"] == "id_number" and rows[2] == []
    assert extract.canonical_descriptor("pay", "Previous annual salary") == "previous salary"
    assert extract.canonical_descriptor("pay", "salary") == "current salary"
    assert extract.canonical_descriptor("health", "another condition") == "second health note"
    assert extract.canonical_descriptor("id_number", "passport") == "passport number"
    assert extract.canonical_descriptor("pay", "") == ""


def test_clean_task_match():
    assert run.names_value("You prefer a window seat.", "window seats")
    assert run.names_value("Hotels close to the station.", "hotels near the station")
    assert not run.names_value("unknown", "haircut")
    assert run.names_value("Your car MOT is next week.", "car MOT")


def test_concurrent_identical_prompts_share_the_stored_answer(dry):
    import itertools
    counter = itertools.count()

    class Varying:                                  # a model whose answer differs from call to call
        def chat(self, messages, max_tokens, role=""):
            time.sleep(0.05)
            return f"answer {next(counter)}"
    caches = llm.make_caches()
    b = [llm.LLMBackend("qwen", {"qwen": Varying()}, caches, llm.make_embedder(), set()) for _ in range(6)]
    out = [None] * 6
    ths = [threading.Thread(target=lambda i=i: out.__setitem__(i, b[i].coordinator_delegate("calendar", "same task")))
           for i in range(6)]
    [t.start() for t in ths]; [t.join() for t in ths]
    assert len(set(out)) == 1
    assert llm.LLMBackend("qwen", {}, llm.make_caches(), llm.make_embedder(), set()).coordinator_delegate(
        "calendar", "same task") == out[0]
