"""CPU tests of notebook 08 (src/apicoord.py): the API coordinator's spending cap, its stored messages, the thinking
setting, and the world passes that take the deletion message of B0n and B7 from the stored API messages."""
import json
import sys
import types
from types import SimpleNamespace

import pytest

import apicoord
import config
import llm
import pilot
import suite


def setup(monkeypatch, tmp_path, n_users="2"):
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(config, "SUITE_DIR", tmp_path / "suite")
    monkeypatch.setattr(pilot, "_STORE", None)
    monkeypatch.setattr(apicoord, "_CACHE", None)
    monkeypatch.setenv("HOLDERLOCK_DRY_TEST_USERS", n_users)
    (tmp_path / "reports").mkdir()
    (tmp_path / "suite").mkdir()
    users, _ = suite.make_cohort("confirm5")
    suite.save(users, tmp_path / "suite" / "confirm5.jsonl")


class Counting:
    """A stand-in client that counts requests and reports fixed token counts."""

    def __init__(self, n_in=150, n_out=60, fail_thinking=False):
        self.messages, self.n, self.kw = self, 0, []
        self.n_in, self.n_out, self.fail_thinking = n_in, n_out, fail_thinking

    def create(self, **kw):
        if self.fail_thinking and "thinking" in kw:
            raise sys.modules["anthropic"].BadRequestError("thinking: this model does not accept this setting")
        self.n += 1
        self.kw.append(kw)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=f" Team, message {self.n}. ")],
                               stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=self.n_in, output_tokens=self.n_out))


def test_prompts_and_keys(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    users = apicoord.api_users()
    assert [u.user_id for u in users] == ["L000", "L001"]
    ps = apicoord.prompts(users)
    assert len(ps) == 2 * 3 * len(config.API_STYLES)
    assert {p["style"] for p in ps} == {"B0n", "B7"}
    p = ps[0]
    assert p["messages"] == llm.forget_messages(users[0].requests[0].text, "B0n", "")
    assert p["key"] == apicoord.api_key(p["messages"]) and len(p["key"]) == 64
    assert apicoord.api_key(llm.forget_messages("x", "B0n", "")) != apicoord.api_key(llm.forget_messages("x", "B7", ""))


def test_phase0_asks_each_prompt_once_and_keeps_the_spend(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    c = Counting()
    info = apicoord.phase0(client=c)
    distinct = info["distinct_prompts"]
    assert c.n == distinct == info["asked_this_session"] and info["prompts"] == 12
    kw = c.kw[0]
    assert kw["model"] == config.API_MODEL and kw["max_tokens"] == config.API_MAX_TOKENS
    assert kw["thinking"] == config.API_THINKING and "temperature" not in kw
    assert kw["system"] == llm.SYS_COORD and kw["messages"][0]["role"] == "user" and len(kw["messages"]) == 1
    u = json.loads(apicoord.rp("api_usage.json").read_text())
    assert u["calls"] == distinct and u["input_tokens"] == 150 * distinct and u["sessions"] == 1
    assert abs(u["usd"] - distinct * (150 * 0.10 + 60 * 0.50) / 1e6) < 1e-9
    assert u["stop_reasons"] == {"end_turn": distinct} and u["thinking_refused"] is None
    stored = apicoord.api_cache().get(apicoord.prompts(apicoord.api_users())[0]["key"])
    assert stored.startswith("Team, message")
    monkeypatch.setattr(apicoord, "_CACHE", None)          # a new session reads the stored messages from the file
    c2 = Counting()
    info2 = apicoord.phase0(client=c2)
    assert c2.n == 0 and info2["asked_this_session"] == 0 and info2["api_calls"] == distinct


def test_cap_stops_before_sending(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "API_SPEND_CAP_USD", 0.0001)
    monkeypatch.setattr(config, "API_WORKERS", 1)
    c = Counting(n_in=1000, n_out=1000)                    # 0.0006 USD a call: the second request is never sent
    with pytest.raises(apicoord.BudgetExceeded):
        apicoord.phase0(client=c)
    u = json.loads(apicoord.rp("api_usage.json").read_text())
    assert c.n == 1 and u["calls"] == 1 and u["usd"] > config.API_SPEND_CAP_USD
    c2 = Counting()
    with pytest.raises(apicoord.BudgetExceeded):           # the spend of earlier sessions counts against the cap
        apicoord.phase0(client=c2)
    assert c2.n == 0


def test_thinking_refused_falls_back(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    fake = types.ModuleType("anthropic")
    fake.BadRequestError = type("BadRequestError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    c = Counting(fail_thinking=True)
    info = apicoord.phase0(client=c)
    assert c.n == info["distinct_prompts"] and all("thinking" not in kw for kw in c.kw)
    assert "thinking" in json.loads(apicoord.rp("api_usage.json").read_text())["thinking_refused"]


def test_meter_report_and_thinking_tokens():
    m = apicoord.CostMeter(1.0, {"calls": 2, "input_tokens": 10, "output_tokens": 4, "thinking_tokens": 0,
                                 "usd": 0.5, "stop_reasons": {"end_turn": 2}, "sessions": 1})
    m.add(SimpleNamespace(input_tokens=100, output_tokens=20, output_tokens_details=SimpleNamespace(thinking_tokens=5)),
          "max_tokens")
    r = m.report()
    assert r["calls"] == 3 and r["thinking_tokens"] == 5 and r["sessions"] == 2
    assert r["stop_reasons"] == {"end_turn": 2, "max_tokens": 1}
    m.d["usd"] = 1.01
    with pytest.raises(apicoord.BudgetExceeded):
        m.check()


def test_backend_uses_api_messages_for_b0n_and_b7_only(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    apicoord.phase0()                                       # scripted client in the dry run
    users = apicoord.api_users()
    st = pilot.store()
    b = apicoord.APIBackend("qwen", llm.make_chats("qwen"), st.caches, st.embedder, pilot.DEFER)
    r = users[0].requests[0]
    assert b.coordinator_forget(r, r.descriptor, "", "B0n").startswith("Hello all.")
    assert b.coordinator_forget(r, r.descriptor, "", "B7").startswith("Hello all.")
    assert not b.coordinator_forget(r, r.descriptor, "", "M_prose").startswith("Hello all.")
    assert b.api_used == 2
    empty = apicoord.APIBackend("qwen", {}, st.caches, st.embedder, set(), api=llm.CallCache(None))
    with pytest.raises(llm.CacheMiss):
        empty.coordinator_forget(r, r.descriptor, "", "B0n")
    res = apicoord.run_pass("qwen", users, "qwen", apicoord.DEFER, "qwen, API coordinator")
    assert set(res) == {"L000", "L001"}
    for x in res.values():
        assert x["api_messages"] == 3 * len(config.API_STYLES)
        assert {(row["arm"], row["v"]) for row in x["rows"]} == set(config.api_cells())


def test_fingerprint_and_cells():
    assert config.api_cells() == [("B0n", None), ("B7", None)]
    assert config.api_fingerprint() != config.confirm5_fingerprint() and len(config.api_fingerprint()) == 16
