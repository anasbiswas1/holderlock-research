"""CPU tests of notebook 07e (src/confirm5.py): amendment 5 written before the users L000 to L099 exist, and the
confirmation pass under the sensitive-only compartment sweep."""
import json

import pytest

import config
import confirm
import confirm5
import pilot
import suite


def fake_reports(rep):
    m = config.FINAL_METHOD
    t = lambda md, lo: {"users": 100, "mean_diff": md, "lower95": lo, "holds": lo > -0.03}
    c5 = {"tests": {f"{m}@qwen@0.7": t(-0.01, -0.03), "M_sweep@qwen@none": t(-0.02, -0.04)},
          "net_of_control": {f"{m}@qwen@0.7": {"users": 100, "mean_diff": 0.008, "lower95": 0.004}}}
    (rep / "04_c5.json").write_text(json.dumps(c5))
    (rep / "07_c5.json").write_text(json.dumps(c5))
    (rep / "07b_summary.json").write_text(json.dumps({"tasks_lost_by_sweep": {"qwen": 20, "llama": 8},
                                                       "lost_with_all_copies_removed": {"qwen": 8, "llama": 8}}))
    tasks, targets = [], []
    for c in ("test", "confirm"):
        for md in pilot.WORLDS:
            for s, rem in (("all", 80), ("sensitive", 40)):
                tasks.append({"cohort": c, "model": md, "arm": m, "v": "0.7", "scope": s, "copies_before": 3400,
                              "copies_after": 3400 - rem})
                targets.append({"cohort": c, "model": md, "arm": m, "v": "0.7", "scope": s, "target_items_left": 18})
    (rep / "07c_summary.json").write_text(json.dumps({"adopt": True, "tasks": tasks, "targets": targets}))
    (rep / "07d_c5.json").write_text(json.dumps({"tests": {f"{c}|{m}_sens@{md}@0.7": t(-0.005, -0.02)
                                                           for c in ("test", "confirm") for md in pilot.WORLDS}}))


def test_amendment5_then_users_then_pass(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(config, "DOCS", tmp_path / "docs")
    monkeypatch.setattr(config, "SUITE_DIR", tmp_path / "suite")
    monkeypatch.setattr(pilot, "_STORE", None)
    monkeypatch.setenv("HOLDERLOCK_DRY_TEST_USERS", "2")
    for d in ("reports", "docs"):
        (tmp_path / d).mkdir()
    (tmp_path / "docs" / "amendments.md").write_text("# Amendments\n\n## Amendment 4 (earlier)\n\n1. x\n")
    fake_reports(tmp_path / "reports")
    monkeypatch.setattr(confirm5.testrun, "frozen", lambda: {"m3": 0.04, "m4": 0.03, "forget_sim": 0.475, "reader_chars": 24000})
    with pytest.raises(AssertionError):
        confirm5.confirm5_users()                           # no users before amendment 5 is on file
    assert confirm5.write_amendment5() and not confirm5.write_amendment5()
    text = (tmp_path / "docs" / "amendments.md").read_text()
    assert text.count("## Amendment 5 ") == 1 and "L000 to L099" in text and "sensitive category" in text
    users = confirm5.confirm5_users()
    assert len(users) == 2 and all(u.user_id.startswith("L") for u in users)
    assert config.SWEEP_SCOPE == "sensitive"
    res = confirm.run_pass("qwen", users, "qwen", confirm5.DEFER, "qwen L")
    assert set(res) == {u.user_id for u in users} and all(r["tasks"] for r in res.values())
    assert config.confirm5_fingerprint() != config.confirm_fingerprint()
