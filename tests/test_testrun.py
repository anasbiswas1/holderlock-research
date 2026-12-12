"""CPU tests of the test-cohort pipeline (src/testrun.py) with scripted answers on two test users: the pilot's
freeze is required, the passes run every test cell, and the claims and E1 to E4 tables are computed."""
import json

import pandas as pd
import pytest

import config
import pilot
import run
import suite
import testrun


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
    monkeypatch.setattr(config, "BOOTSTRAP", 500)
    (tmp_path / "reports").mkdir(); (tmp_path / "docs").mkdir()
    (config.REPORTS / f"{config.PILOT_PREFIX}_forget_sim.json").write_text('{"threshold": 0.6}')
    config.reset_forget_sim()
    yield tmp_path
    config.reset_forget_sim()


def write_rules(decision: str):
    fr = None if decision != "go" else {"m3": 0.04, "m4": 0.03, "method": config.METHOD, "forget_sim": 0.6,
                                         "reader_chars": config.READER_CHARS}
    (config.REPORTS / f"{config.PILOT_PREFIX}_rules.json").write_text(
        json.dumps({"decision": {"decision": decision, "why": "x"}, "frozen": fr}))


def test_cells_drop_hlw_and_keep_plan_count():
    cells = config.test_run_cells()
    assert len(cells) == 23 and not any(a == "HLw" for a, _ in cells)
    assert ("HLxd", 1.0) in cells and ("M_sweep", None) in cells


def test_no_test_users_without_a_go(dry):
    write_rules("dig")
    with pytest.raises(AssertionError):
        testrun.frozen()
    write_rules("go")
    assert testrun.frozen()["m3"] == 0.04


def test_test_users_are_generated_once_and_reloaded(dry):
    a = testrun.test_users()
    info = json.loads(testrun.rp("suite_test.json").read_text())
    assert len(a) == 100 and 0.35 <= info["selective_share"] <= 0.45
    assert all(u.user_id.startswith("T") for u in a)
    b = testrun.test_users()
    assert [u.to_json() for u in a] == [u.to_json() for u in b]


def test_copy_detail_and_message_value():
    import serving, world as world_mod, extract, arms
    u = suite.make_user("T", 0)
    b = serving.StandInBackend()
    w = world_mod.build_world(u, b)
    extract.index_world(w, b)
    r = u.requests[0]
    w1 = w.copy()
    arms.apply(w1, r, "B0f", None, b)
    d = run.copy_detail(w, w1, u.fact(r.target))
    assert d and all(k.split("|")[0] in ("verbatim", "paraphrase", "partial") for k in d)
    assert all(0 <= a <= bb for bb, a in d.values())
    w2 = w.copy()
    arms.apply(w2, r, "B6", None, b)
    assert sum(a for _, a in run.copy_detail(w, w2, u.fact(r.target)).values()) == 0


def test_passes_claims_and_tables(dry, monkeypatch):
    write_rules("go")
    users = [suite.make_user("T", i) for i in range(2)]
    monkeypatch.setattr(testrun, "test_users", lambda: users)
    testrun.run_pass("qwen", users, "qwen", testrun.DEFER, "q")
    testrun.run_pass("llama", users, "llama", testrun.DEFER, "l")
    testrun.run_pass("qwen", users, "llama", set(), "q read")
    testrun.run_pass("llama", users, "qwen", set(), "l read")
    info = testrun.phase4()
    df = pd.read_csv(testrun.rp("rows.csv"))
    assert len(df) == 2 * len(users) * 3 * len(config.test_run_cells()) == info["rows"]
    cl = json.loads(testrun.rp("claims.json").read_text())
    assert set(cl["C3"]["tests"]) == {f"B2h-{config.METHOD}@{m}@{v}" for m in pilot.WORLDS for v in ("0.7", "0.4")}
    assert len(cl["C4"]["tests"]) == 6 and len(cl["C2"]["settings"]) == 6
    for x in list(cl["C3"]["tests"].values()) + list(cl["C4"]["tests"].values()):
        assert x["p_holm"] >= x["p"]
    for name in ("e1_messages.csv", "e2_storage.csv", "e3_cells.csv", "e4_copies.csv", "e4_conditions.csv", "checks.json",
                 "calls.json"):
        assert testrun.rp(name).exists(), name
    e3 = pd.read_csv(testrun.rp("e3_cells.csv"))
    assert "col_net" in e3 and len(e3) == 2 * len(config.test_run_cells())
    e1 = pd.read_csv(testrun.rp("e1_messages.csv"))
    b0f = e1[e1.arm == "B0f"]
    assert b0f.with_value.sum() > 0
