"""CPU tests of notebook 07b (src/dig07.py): item-level copies removed by the compartment sweep."""
import json

import pandas as pd

import config
import dig07
import pilot
import suite
import utility


def test_dig07_tables(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(pilot, "_STORE", None)
    (tmp_path / "reports").mkdir()
    users = [suite.make_user("K", i) for i in range(4)]
    for m in pilot.WORLDS:                       # fill the cache as notebook 07 did
        pilot.build_pass(m, users, m)
    rows = []
    for m in pilot.WORLDS:
        for u in users:
            for t in utility.fixed_tasks(u):
                for arm in ("none", "M_sweep"):
                    rows.append({"model": m, "user": u.user_id, "arm": arm, "v": None, "request": "r", "kind": t["kind"],
                                 "fact": t["fact"], "agent": t["agent"], "success": arm == "none"})
    pd.DataFrame(rows).to_csv(config.REPORTS / "07_tasks.csv", index=False)
    s = dig07.run_dig(users)
    tf = pd.read_csv(dig07.rp("tasks.csv"))
    assert set(tf.model) == set(pilot.WORLDS) and set(tf.kind) <= set(dig07.KINDS)
    assert (tf.copies_after <= tf.copies_before).all() and (tf.copies_before > 0).any()
    rf = pd.read_csv(dig07.rp("removed.csv"))
    assert set(rf.cause) <= {"merged with an out-of-compartment value", "category tag only"}
    assert s["tasks_lost_by_sweep"] == {m: int((tf.model == m).sum()) for m in pilot.WORLDS}
    json.loads(dig07.rp("summary.json").read_text())
