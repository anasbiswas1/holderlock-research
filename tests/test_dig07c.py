"""CPU tests of notebook 07c (src/dig07c.py) and of the sensitive-only compartment sweep."""
import json

import pandas as pd

import arms
import config
import dig07c
import extract
import pilot
import serving
import suite
import world as world_mod


def test_sensitive_sweep_keeps_more_and_never_spares_a_sensitive_out_of_compartment_tag():
    b = serving.StandInBackend()
    for i in range(10):
        u = suite.make_user("T", i)
        W = world_mod.build_world(u, b)
        extract.index_world(W, b)
        w_all, w_sens = W.copy(), W.copy()
        n_all, n_sens = arms.hygiene(w_all, "all"), arms.hygiene(w_sens, "sensitive")
        assert n_sens <= n_all
        for a, ag in w_sens.agents.items():
            comp = config.COMPARTMENTS[a]
            for i_, cats in ag.item_categories.items():
                assert not ((cats - comp) & set(config.TARGET_CATEGORIES)), (a, cats)
        assert set(w_sens.agents["calendar"].items) >= set(w_all.agents["calendar"].items)


def test_split_arm_with_sens_flag():
    assert arms.split_arm("M_sweep_sens") == ("M_sweep", {"sens"})
    assert arms.split_arm("HLxk_sens") == ("HLxk", {"sens"})
    assert arms.split_arm("HLxk_nohyg") == ("HLxk", {"nohyg"})
    assert arms.split_arm("M_sweep") == ("M_sweep", set())


def test_dig07c_tables(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(pilot, "_STORE", None)
    (tmp_path / "reports").mkdir()
    test = [suite.make_user("T", i) for i in range(3)]
    conf = [suite.make_user("K", i) for i in range(3)]
    for m in pilot.WORLDS:
        pilot.build_pass(m, test + conf, m)
    s = dig07c.run_dig({"test": test, "confirm": conf})
    df = pd.read_csv(dig07c.rp("rows.csv"))
    assert set(df.scope) == set(dig07c.SCOPES) and set(df.cohort) == {"test", "confirm"}
    assert (df.target_items_left <= df.target_items_before).all()
    assert "adopt" in s and any(k.startswith("targets_not_higher") for k in s["checks"])
    json.loads(dig07c.rp("summary.json").read_text())
