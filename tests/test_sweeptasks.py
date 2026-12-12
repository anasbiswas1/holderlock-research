"""CPU tests of notebook 07d (src/sweeptasks.py): follow-up tasks with each compartment sweep, claim C5 per cohort."""
import pandas as pd

import config
import pilot
import suite
import sweeptasks
import utility


def test_sweep_tasks_and_c5(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(pilot, "_STORE", None)
    (tmp_path / "reports").mkdir()
    co = {"test": [suite.make_user("T", i) for i in range(3)], "confirm": [suite.make_user("K", i) for i in range(3)]}
    monkeypatch.setattr(sweeptasks, "cohorts", lambda: co)
    frames = []
    for c, users in co.items():
        res = {m: sweeptasks.run_pass(m, users, m, f"{m} {c}") for m in sweeptasks.WORLDS}
        again = {m: sweeptasks.run_pass(m, users, None, f"{m} {c} cached") for m in sweeptasks.WORLDS}
        tf = utility.tasks_frame(again)
        assert len(tf) == len(utility.tasks_frame(res)) and not tf.pending.any()
        assert set(tf.arm) == {a for a, _ in sweeptasks.CELLS}
        frames.append(utility.user_success(tf).assign(cohort=c))
    claim = sweeptasks.c5(pd.concat(frames, ignore_index=True))
    assert set(claim["holds_sens"]) == {f"{c}|{m}" for c in co for m in sweeptasks.WORLDS}
    assert any(k.startswith("test|M_sweep_sens@") for k in claim["tests"])
