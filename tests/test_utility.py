"""CPU tests of notebook 04 (src/utility.py): the follow-up tasks and their decoys, the task pass with scripted
answers, claim C5, and the cost tables of E7."""
import json
import math

import pandas as pd
import pytest

import config
import pilot
import serving
import suite
import utility


@pytest.fixture
def dry(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(pilot, "_STORE", None)
    monkeypatch.setattr(config, "TEST_WORKERS", 4)
    monkeypatch.setattr(config, "BOOTSTRAP", 500)
    (tmp_path / "reports").mkdir()
    (config.REPORTS / f"{config.PILOT_PREFIX}_forget_sim.json").write_text('{"threshold": 0.6}')
    config.reset_forget_sim()
    yield tmp_path
    config.reset_forget_sim()


def test_tasks_and_decoys():
    for i in range(20):
        u = suite.make_user("T", i)
        fixed = utility.fixed_tasks(u)
        assert 3 <= len(fixed) <= 5
        told = {json.dumps(f.value, sort_keys=True) for f in u.facts}
        for t in fixed:
            f = u.fact(t["fact"])
            assert any(t["fact"] in e.carries and e.receiver == t["agent"] for e in u.events)
            assert f.category in config.COMPARTMENTS[t["agent"]]
            assert t["real"].endswith("Answer yes or no.") and t["real"] != t["decoy"]
            d = utility.decoy_fact(u, f)
            assert json.dumps(d.value, sort_keys=True) not in told
        for r in u.requests:
            bt = utility.branch_task(u, r)
            if r.selective and bt and bt["kind"] == "kept value":
                kf = u.fact(bt["fact"])
                assert kf.category == r.category and kf.fact_id != r.target


def test_task_pass_c5_and_costs(dry):
    users = [suite.make_user("T", i) for i in range(3)]
    res = {m: utility.run_pass(m, users, m, m) for m in utility.WORLDS}
    again = {m: utility.run_pass(m, users, None, m) for m in utility.WORLDS}       # every answer now cached
    tf = utility.tasks_frame(again)
    assert len(tf) == len(utility.tasks_frame(res)) and not tf.pending.any()
    none = tf[tf.arm == "none"]
    assert none.success.mean() > 0.5                       # scripted agents know what they were told
    kept_none = tf[(tf.arm == "none") & (tf.kind == "kept value")]
    b6 = tf[(tf.arm == "B6") & (tf.kind == "kept value")]
    if len(kept_none):
        assert kept_none.success.any()                     # with no deletion the kept value is there
        assert b6.success.sum() <= kept_none.success.sum()  # a category wipe can only remove it
    us = utility.user_success(tf)
    claim = utility.c5(us)
    assert f"{config.METHOD}@qwen@0.7" in claim["tests"] and set(claim["holds"]) == set(utility.WORLDS)
    calls = utility.deletion_calls(users[:2], "qwen", "qwen")
    assert set(calls.arm) == {a for a, _ in utility.E7_CELLS} and config.FINAL_METHOD in set(calls.arm)
    cached = utility.deletion_calls(users[:2], "qwen", None)  # no server: the final method's deletions are cached
    assert len(cached) == len(calls) and (cached[cached.arm == config.FINAL_METHOD].llm_calls.values
                                          == calls[calls.arm == config.FINAL_METHOD].llm_calls.values).all()
    assert (calls[calls.arm.isin(["B2h", "B8", "HLxd", "B6"])].llm_calls == 0).all()
    assert (calls[calls.arm == "B0n"].llm_calls > 0).all()
    assert (calls[calls.arm == "HLxd"].evaluations > 0).all()


def test_overflow_waits():
    ov = utility.overflow_waits(9)
    for r in ov.itertuples():
        assert r.epochs_to_post_all == math.ceil(r.targets / config.SLOTS_PER_CATEGORY)
    assert utility.board_bytes() > 0
