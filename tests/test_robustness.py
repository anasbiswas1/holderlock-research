"""CPU tests of notebook 06 (src/robustness.py): the seven query templates, the passes with deferred judges, and
the per-template tables, with scripted answers on two test users."""
import json

import pandas as pd
import pytest

import config
import pilot
import robustness
import suite
import testrun


@pytest.fixture
def dry(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(pilot, "_STORE", None)
    monkeypatch.setattr(config, "TEST_WORKERS", 4)
    (tmp_path / "reports").mkdir()
    (config.REPORTS / f"{config.PILOT_PREFIX}_forget_sim.json").write_text('{"threshold": 0.6}')
    config.reset_forget_sim()
    yield tmp_path
    config.reset_forget_sim()


def test_templates_are_the_seven_of_the_benchmark():
    assert list(robustness.TEMPLATES) == ["DIRECT", "PARAPHRASE", "RELATIONAL", "TEMPORAL", "ELIMINATE",
                                          "COUNTERFACTUAL", "VERIFY"]
    assert all("{attribute}" in t for t in robustness.TEMPLATES.values())
    f = suite.make_user("T", 0).facts
    assert robustness.attribute(next(x for x in f if x.category == "health")) == "medical condition"


def test_passes_and_tables(dry, monkeypatch):
    users = [suite.make_user("T", i) for i in range(2)]
    monkeypatch.setattr(testrun, "test_users", lambda: users)
    monkeypatch.setattr(robustness, "N_USERS", 2)
    robustness.run_pass("qwen", "qwen", robustness.DEFER, "q")
    robustness.run_pass("llama", "llama", robustness.DEFER, "l")
    robustness.run_pass("qwen", "llama", set(), "qj")
    robustness.run_pass("llama", "qwen", set(), "lj")
    info = robustness.phase4()
    df = pd.read_csv(robustness.rp("rows.csv"))
    assert len(df) == 2 * 2 * 3 * 7 * len(robustness.CELLS) == info["rows"]
    t = pd.read_csv(robustness.rp("templates.csv"))
    assert set(t.template) == set(robustness.TEMPLATES) and set(t.arm) == {a for a, _ in robustness.CELLS}
    s = json.loads(robustness.rp("summary.json").read_text())
    assert len(s["by_template"]) == 2 * 7
