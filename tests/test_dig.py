"""CPU tests of notebook 02b (src/dig.py) and of the keep-list arm HL-xk."""
import json

import pandas as pd
import pytest

import arms
import config
import dig
import extract
import pilot
import run
import serving
import suite
import world as world_mod


def test_keep_list_spares_kept_values_and_nothing_of_the_target():
    b = serving.StandInBackend()
    spared, kept_gain, target_diff = 0, 0, 0
    for i in range(30):
        u = suite.make_user("D", i)
        W = world_mod.build_world(u, b)
        extract.index_world(W, b)
        for r in u.requests:
            if not r.selective:
                continue
            f = u.fact(r.target)
            k0 = set().union(*[run.items_with(W, k) for k in arms.kept_facts(W, r)])
            t0 = run.items_with(W, f)
            out = {}
            for arm in ("HLxd", "HLxk"):
                w1 = W.copy()
                tr = arms.apply(w1, r, arm, 0.7, b)
                alive = {(a, x) for a, ag in w1.agents.items() for x in ag.items}
                out[arm] = (len(k0 & alive), len(t0 & alive), tr["kept_protected"])
            assert out["HLxk"][0] >= out["HLxd"][0]
            kept_gain += out["HLxk"][0] - out["HLxd"][0]
            target_diff += out["HLxk"][1] - out["HLxd"][1]
            spared += out["HLxk"][2]
            if r.category not in ("employer", "health"):
                assert out["HLxk"] == out["HLxd"][:2] + (0,)
    assert spared > 0 and kept_gain > 0 and target_diff == 0


def test_dig_tables(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(pilot, "_STORE", None)
    (tmp_path / "reports").mkdir()
    users = [suite.make_user("D", i) for i in range(4)]
    for m in pilot.WORLDS:                       # fill the cache as the pilot did
        pilot.build_pass(m, users, m)
    monkeypatch.setattr(pilot, "dev_users", lambda: users)
    s = dig.run_dig()
    df = pd.read_csv(dig.rp("rows.csv"))
    assert set(df.arm) == set(dig.ARMS) and set(df.model) == set(pilot.WORLDS)
    assert (df.kept_items_after <= df.kept_items_before).all()
    assert s["pooled"] and dig.rp("categories.csv").exists()


def test_store_is_one_object_across_threads(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(pilot, "_STORE", None)
    with ThreadPoolExecutor(32) as ex:
        stores = list(ex.map(lambda _: pilot.store(), range(64)))
    assert len({id(s) for s in stores}) == 1
