import math

import bounds
import guess
import stats


def test_review_employer_numbers():
    assert round(guess.exact_gain("employer", 1), 4) == 0.0895
    assert round(guess.exact_gain("employer", 2), 4) == 0.1468
    assert round(guess.exact_gain("employer", 4), 4) == 0.2212
    assert round(guess.exact_gain("employer", 8), 4) == 0.307


def test_ideal_game_counts_final_guess():
    ps = [0.5, 0.5]
    assert guess.ideal_gain(ps, 1) == 0.5      # a miss names the other value


def test_budgets():
    b = guess.budgets()
    assert b["employer"]["budget"] == 0 and b["health"]["budget"] == 0
    assert b["pay"]["HLx"] == {"exact": 1}
    for c, v in b.items():
        if v["budget"]:
            assert sum(v["HLx"].values()) == sum(v["HLw"].values()) == v["budget"]
            assert v["gain_HLx"] <= 0.02 + 1e-9 and v["gain_HLw"] <= 0.02 + 1e-9


def test_hb_and_binomial():
    assert abs(bounds.hb_pvalue(0.0, 0.02, 100) - 0.98 ** 100) < 1e-9
    assert abs(bounds.binom_upper(0, 100) - (1 - 0.05 ** (1 / 100))) < 1e-6
    assert bounds.hb_upper(0.0, 183) < bounds.hb_upper(0.0, 100)
    assert bounds.hb_upper(0.05, 100) > 0.05


def test_stats():
    lo, hi = stats.wilson(0, 100)
    assert lo == 0.0 and hi < 0.04
    r = stats.studentised_lower([0.2] * 30)
    assert abs(r["lower"] - 0.2) < 1e-12
    h = stats.holm({"a": 0.01, "b": 0.04})
    assert h["a"] == 0.02 and h["b"] == 0.04
