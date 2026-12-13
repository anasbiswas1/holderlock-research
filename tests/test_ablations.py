"""CPU tests of notebook 05 (src/ablations.py and the ablation hooks in arms, world and extract), with scripted
answers on two test users."""
import json

import pandas as pd
import pytest

import ablations
import arms
import config
import evaluate as ev
import extract
import pilot
import serving
import suite
import testrun
import world as world_mod


@pytest.fixture
def dry(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.delenv("HOLDERLOCK_DRY_TEST_USERS", raising=False)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(config, "DOCS", tmp_path / "docs")
    monkeypatch.setattr(config, "SUITE_DIR", tmp_path / "suite_data")
    monkeypatch.setattr(pilot, "_STORE", None)
    monkeypatch.setattr(config, "TEST_WORKERS", 4)
    monkeypatch.setattr(config, "BOOTSTRAP", 300)
    (tmp_path / "reports").mkdir(); (tmp_path / "docs").mkdir()
    (config.REPORTS / f"{config.PILOT_PREFIX}_forget_sim.json").write_text('{"threshold": 0.6}')
    (config.REPORTS / f"{config.PILOT_PREFIX}_rules.json").write_text(json.dumps(
        {"decision": {"decision": "go", "why": "x"},
         "frozen": {"m3": 0.04, "m4": 0.03, "method": config.METHOD, "forget_sim": 0.6, "reader_chars": config.READER_CHARS}}))
    config.reset_forget_sim()
    yield tmp_path
    config.reset_forget_sim()


def world(u, b=None):
    b = b or serving.StandInBackend()
    w = world_mod.build_world(u, b)
    extract.index_world(w, b)
    return w, b


def test_split_arm_keeps_existing_names():
    assert arms.split_arm("M_prose") == ("M_prose", set()) and arms.split_arm("M_sweep") == ("M_sweep", set())
    assert arms.split_arm("HLxd_nohyg") == ("HLxd", {"nohyg"}) and arms.split_arm("B2h_nolin") == ("B2h", {"nolin"})


def test_ablation_arms_remove_less():
    more = {"lock": 0, "nohyg": 0, "nolin": 0}
    for i in range(6):
        u = suite.make_user("T", i)
        w, b = world(u)
        for r in u.requests:
            n = {}
            for arm in ("HLxd", "HLlock", "HLxd_nohyg", "HLxd_nolin"):
                w1 = w.copy()
                n[arm] = arms.apply(w1, r, arm, 0.7, b)["deleted"]
            assert n["HLlock"] <= n["HLxd"] and n["HLxd_nohyg"] <= n["HLxd"] and n["HLxd_nolin"] <= n["HLxd"]
            more["lock"] += n["HLxd"] > n["HLlock"]; more["nohyg"] += n["HLxd"] > n["HLxd_nohyg"]
            more["nolin"] += n["HLxd"] > n["HLxd_nolin"]
    assert all(v > 0 for v in more.values())


def test_session_writer_and_regex_extractor():
    u = suite.make_user("T", 3)
    b = serving.StandInBackend(); b.writer_mode = "session"
    w = world_mod.build_world(u, b)
    mems = [it for ag in w.agents.values() for it in ag.items.values() if it.kind == "memory"]
    pairs = {(e.receiver, e.session) for e in u.events}
    assert b.calls["writer"] == len(pairs) and any(len(m.sources) > 1 for m in mems)
    b2 = serving.StandInBackend(); b2.regex_only = True
    w2 = world_mod.build_world(u, b2)
    b2.reset()
    extract.index_world(w2, b2)
    assert b2.calls.get("extractor", 0) == 0
    assert any(w2.agents[a].candidates for a in w2.agents)


def test_variants_and_tables(dry, monkeypatch):
    users = [suite.make_user("T", i) for i in range(2)]
    monkeypatch.setattr(testrun, "test_users", lambda: users)
    monkeypatch.setattr(ablations, "N_USERS", 2)
    testrun.rp("suite_test.json").write_text(json.dumps({"offset": 0, "users": 2}))
    for w, s, d in (("qwen", "qwen", testrun.DEFER), ("llama", "llama", testrun.DEFER), ("qwen", "llama", set()),
                    ("llama", "qwen", set())):
        testrun.run_pass(w, users, s, d, "x")
    pd.concat([pilot.rows_frame({m: testrun.run_pass(m, users, None, set(), "f")}) for m in pilot.WORLDS]).to_csv(
        testrun.rp("rows.csv"), index=False)
    for v in ablations.VARIANTS:
        ablations.run_variant(v, "qwen", pilot.DEFER, v)
        ablations.run_variant(v, "llama", set(), v)
    info = ablations.phase3()
    s = json.loads(ablations.rp("summary.json").read_text())
    assert info["consistent_with_nb02"], s["consistency_with_nb02"]
    assert s["no_cover"]["adv"] == 1.0
    assert [r["position"] for r in s["sequential"]] == [1, 2, 3]
    cf = pd.read_csv(ablations.rp("cells.csv"))
    assert set(cf.variant) == {"main", "regex", "session", "unforced"}
    assert len(cf[cf.variant == "main"]) == len(ablations.MAIN_CELLS)
