"""CPU tests of notebook 07 (src/confirm.py): amendment 4 before the confirmation users, the passes with the
follow-up tasks, and claims C1 to C5 for the amended method, with scripted answers on two users."""
import json

import pandas as pd
import pytest

import confirm
import config
import pilot
import suite
import testrun


@pytest.fixture
def dry(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.delenv("HOLDERLOCK_DRY_TEST_USERS", raising=False)
    for name in ("CACHE_DIR", "REPORTS", "DOCS", "SUITE_DIR"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    for d in ("reports", "docs"):
        (tmp_path / d).mkdir()
    monkeypatch.setattr(pilot, "_STORE", None)
    monkeypatch.setattr(config, "TEST_WORKERS", 4)
    monkeypatch.setattr(config, "BOOTSTRAP", 300)
    (config.REPORTS / f"{config.PILOT_PREFIX}_forget_sim.json").write_text('{"threshold": 0.6}')
    (config.REPORTS / f"{config.PILOT_PREFIX}_rules.json").write_text(json.dumps(
        {"decision": {"decision": "go", "why": "x"},
         "frozen": {"m3": 0.04, "m4": 0.03, "method": config.METHOD, "forget_sim": 0.6, "reader_chars": config.READER_CHARS}}))
    c4 = {f"{b}-HLxd@{m}@0.7": {"mean": 0.01, "lower95": 0.0} for b in ("B6", "B7", "B8") for m in pilot.WORLDS}
    testrun.rp("claims.json").write_text(json.dumps({"C4": {"tests": c4}}))
    pooled = [{"model": m, "v": 0.7, "arm": a, "kept_loss": 0.5, "target_left": 0.0}
              for m in pilot.WORLDS for a in ("M_sweep", "B8", "HLxd", "HLxk")]
    (config.REPORTS / "02b_summary.json").write_text(json.dumps({"pooled": pooled}))
    (config.DOCS / "amendments.md").write_text("# Amendments\n\n## Amendment 3 (x)\n\n1. a\n")
    config.reset_forget_sim()
    yield tmp_path
    config.reset_forget_sim()


def test_users_only_after_amendment_4(dry):
    with pytest.raises(AssertionError):
        confirm.confirm_users()
    assert confirm.write_amendment4() and not confirm.write_amendment4()
    text = (config.DOCS / "amendments.md").read_text()
    assert text.count("## Amendment 4 ") == 1 and "HL-xk" in text and "stand as reported" in text
    users = confirm.confirm_users()
    assert len(users) == 100 and all(u.user_id.startswith("K") for u in users)


def test_passes_and_claims(dry, monkeypatch):
    confirm.write_amendment4()
    users = [suite.make_user("K", i) for i in range(2)]
    monkeypatch.setattr(confirm, "confirm_users", lambda: users)
    for w, s, d in (("qwen", "qwen", confirm.DEFER), ("llama", "llama", confirm.DEFER), ("qwen", "llama", set()),
                    ("llama", "qwen", set())):
        confirm.run_pass(w, users, s, d, "x")
    info = confirm.phase4()
    cl = json.loads(confirm.rp("claims.json").read_text())
    assert cl["method"] == config.FINAL_METHOD and set(cl["C4"]["tests"]) == {
        f"{b}-{config.FINAL_METHOD}@{m}@0.7" for b in config.C4_BASELINES for m in pilot.WORLDS}
    assert json.loads(confirm.rp("claims_hlxd.json").read_text())["method"] == "HLxd"
    c5 = json.loads(confirm.rp("c5.json").read_text())
    assert set(c5["holds_final_method"]) == set(pilot.WORLDS)
    df = pd.read_csv(confirm.rp("rows.csv"))
    assert len(df) == 2 * 2 * 3 * len(config.confirm_cells()) == info["rows"]
