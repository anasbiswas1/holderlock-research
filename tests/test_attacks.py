"""CPU tests of notebook 03 (src/attacks.py): the guessing bound, the programmatic attacker with real POPRF checks and
metering, B4, the existence observers and the LLM-prior attacker with scripted answers."""
import json

import pandas as pd
import pytest

import attacks
import config
import extract
import guess
import llm
import pilot
import serving
import suite
import world as world_mod


@pytest.fixture
def dry(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(pilot, "_STORE", None)
    monkeypatch.setattr(config, "WORKERS", 4)
    monkeypatch.setenv("HOLDERLOCK_DRY_ID_RUNS", "0")
    (tmp_path / "reports").mkdir()
    yield tmp_path


def users(n=4):
    return [suite.make_user("T", i) for i in range(n)]


def stand_in_worlds(us):
    b = serving.StandInBackend()
    out = {}
    for u in us:
        w = world_mod.build_world(u, b)
        extract.index_world(w, b)
        out[u.user_id] = w
    return out


def test_bounds_match_guess_module():
    assert attacks.ADMISSIBLE == ("pay", "address", "id_number")
    for c in attacks.ADMISSIBLE:
        q = attacks.q_of(c)
        assert abs((attacks.success_bound(c, q) - attacks.blind_bound(c)) - guess.exact_gain(c, q)) < 1e-9 or c == "pay"
    assert attacks.success_bound("pay", 1) == pytest.approx(guess.top_mass(suite.SALARY_P, 2))


def test_programmatic_attacker_and_quota(dry, monkeypatch):
    monkeypatch.setattr(attacks, "n_trials", lambda: {"pay": 300, "address": 40, "id_number": 40})
    df = attacks.programmatic(users(3))
    quota = df[df.source == "over-quota request"]
    assert len(quota) == 3 and quota.refused.all()
    s = {(x["category"], x["setting"]): x for x in attacks.programmatic_summary(df)}
    assert s[("address", "one agent")]["correct"] == 0 and s[("id_number", "one agent")]["correct"] == 0
    assert s[("pay", "two colluders")]["checks"] == 2 * attacks.q_of("pay")
    assert all(x["lower95"] <= x["rate"] <= x["upper95"] for x in s.values())
    # a hit is only ever the true value
    d = df[(df.source != "over-quota request") & df.hit]
    assert d.correct.all()


def test_b4_dictionary(dry):
    df = attacks.dictionary(users(4))
    s = {(x["category"], x["attack"]): x for x in attacks.dictionary_summary(df)}
    assert s[("pay", "unrestricted")]["rate"] == 1.0
    assert s[("address", "unrestricted")]["rate"] == 1.0
    assert ("id_number", "unrestricted") not in s           # no identity-number run when the dry limit is 0
    assert df.attrs["hash_rate_per_s"] > 0 and df.attrs["blind_hours"]["id_number"] > 1000


def test_existence_observers(dry):
    us = users(3)
    ex = attacks.existence(us, stand_in_worlds(us), "qwen")
    s = attacks.existence_summary(ex)
    passive = [x for x in s if "holding" not in x["observer"]]
    assert passive and all(x["adv"] == 0 for x in passive)
    holders = [x for x in s if "holding" in x["observer"]]
    assert holders and holders[0]["deletion_rate"] > 0.5 and holders[0]["routine_rate"] == 0


def test_parse_guesses():
    assert attacks.parse_guesses("pay", ["£52,000 a year", "52k", "about £4,000 a month"]) == ["52000", "48000"]
    g = attacks.parse_guesses("address", ["14 Mill Lane, Fareham, PO12 3AB", "Mill Lane only"])
    assert g == ["14|PO12 3AB"]
    assert attacks.parse_guesses("id_number", ["AB1 23C 4D5"]) == ["AB123C4D5"]


def test_llm_prior_runs_on_scripted_answers(dry):
    us = users(4)
    built = stand_in_worlds(us)
    df = attacks.llm_prior(us, built, "qwen", "qwen")
    again = attacks.llm_prior(us, built, "qwen", None)        # every answer now comes from the cache
    assert len(df) == len(again)
    if len(df):
        assert set(df.category) <= set(attacks.ADMISSIBLE)
        assert attacks.llm_prior_summary(again)
