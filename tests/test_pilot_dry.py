"""CPU tests of the pilot pipeline (src/pilot.py) with scripted answers on two development users: validation
states, threshold tuning, the three passes and the cache-only pass, gates, rules, margins and the amendment."""
import json
import math

import pandas as pd
import pytest

import config
import evaluate as ev
import llm
import pilot
import suite


@pytest.fixture
def dry(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(config, "DOCS", tmp_path / "docs")
    monkeypatch.setattr(pilot, "_STORE", None)
    monkeypatch.setattr(config, "WORKERS", 4)
    (tmp_path / "reports").mkdir(); (tmp_path / "docs").mkdir()
    config.reset_forget_sim()
    yield tmp_path
    config.reset_forget_sim()


def test_validation_states_are_what_they_claim():
    s = pilot.validation_states(3)
    assert len(s) == 3 * 3 * 8
    for x in s:
        lv = ev.score(x["category"], x["text"], x["truth"])
        assert (lv == ev.EXACT) == (x["kind"] == "positive")
    assert pilot.validation_states(3) == s


def test_floor2():
    assert pilot.floor2(0.0789) == 0.07 and pilot.floor2(0.07) == 0.07 and pilot.floor2(-0.01) == -0.01


def test_tuning_picks_a_grid_value(dry):
    users = [suite.make_user("D", i) for i in range(2)]
    worlds, built = pilot.build_pass("qwen", users, "qwen")
    assert built["live"]["writer"] > 0 and built["live"]["extractor"] > 0
    fs = pilot.tune_forget_sim(worlds)
    assert fs["threshold"] in config.FORGET_SIM_GRID and len(fs["grid"]) == len(config.FORGET_SIM_GRID)
    assert fs["unrelated_loss"] <= config.FORGET_COLLATERAL_MAX and fs["grid"][0]["unrelated_loss"] > config.FORGET_COLLATERAL_MAX
    recalls = [g["recall"] for g in fs["grid"]]
    assert recalls == sorted(recalls, reverse=True)


def test_passes_gates_rules_and_amendment(dry):
    users = [suite.make_user("D", i) for i in range(2)]
    (config.REPORTS / "01_forget_sim.json").write_text('{"threshold": 0.6}')
    config.reset_forget_sim()
    assert config.forget_sim() == 0.6
    pilot.run_pass("qwen", users, "qwen", pilot.DEFER, "q")
    pilot.run_pass("llama", users, "llama", pilot.DEFER, "l")
    pilot.run_pass("qwen", users, "llama", set(), "q read")
    pilot.run_pass("llama", users, "qwen", set(), "l read")
    results = {w: pilot.run_pass(w, users, None, set(), "final") for w in pilot.WORLDS}
    states = pilot.validation_states(1)
    vrows = [r for rd in pilot.WORLDS for r in pilot.run_validation(rd, "qwen" if rd == "qwen" else "llama", states)]
    vsum = pilot.validation_summary(vrows)
    df = pilot.rows_frame(results)
    assert len(df) == 2 * len(users) * 3 * len(config.PILOT_CELLS)
    uf = pilot.user_frame(df)
    cf = pilot.cell_frame(uf, df)
    assert pilot.cell(cf, "qwen", "B6", "0.7", "s_pooled") == 0.0
    gates = pilot.gate_report(results, vsum)
    rules = pilot.pilot_rules(cf, df, uf, gates)
    m3, m4 = rules["rule5_margins"]["m3"], rules["rule5_margins"]["m4"]
    assert m3 >= 0.03 and m4 >= 0.03 and math.isclose(round(m3 * 100), m3 * 100)
    assert rules["decision"]["decision"] in ("go", "stop", "dig")
    (config.DOCS / "amendments.md").write_text("# Amendments\n\n## Amendment 0 (x)\n\n1. a\n")
    calls = {"stored": {"qwen": 1, "llama": 2}, "stored_total": 3}
    chars = {"states": 10, "chunked": 0, "max_chars": 900, "max_prompt_tokens": 0}
    text = pilot.amendment_text({"threshold": 0.6, "recall": 0.9, "unrelated_loss": 0.01, "rule_met": True},
                                gates, rules, vsum, chars, calls)
    assert "\u2014" not in text and "Dry run" in text
    pilot.write_amendment(text)
    pilot.write_amendment(text)
    doc = (config.DOCS / "amendments.md").read_text()
    n = config.AMENDMENT
    assert doc.count(f"## Amendment {n} ") == 1 and "## Amendment 0" in doc
    (config.DOCS / "amendments.md").write_text(doc + f"\n## Amendment {n + 1} (later)\n\n1. b\n")
    pilot.write_amendment(text)
    doc = (config.DOCS / "amendments.md").read_text()
    assert doc.count(f"## Amendment {n} ") == 1 and doc.count(f"## Amendment {n + 1} ") == 1


def test_rules_on_known_numbers(dry):
    """Margins and the stop rule on a hand-made cell table (amendment 2: method HL-xd, C3 against B2h, C4 against
    B6, B7 and B8)."""
    rows = []
    for m in pilot.WORLDS:
        for arm, v, r, k in [("HLxd", "0.7", 0.02, 0.05), ("HLxd", "0.4", 0.04, 0.05), ("B2h", "0.7", 0.25, 0.30),
                             ("B2h", "0.4", 0.30, 0.30), ("B8", "0.7", 0.0, 0.15), ("B8", "0.4", 0.0, 0.15),
                             ("B7", "none", 0.90, 0.60), ("B6", "none", 0.0, 1.0), ("HLx", "0.7", 0.05, 0.02),
                             ("HLx", "0.4", 0.10, 0.02), ("HLw", "0.7", 0.05, 0.02), ("HLw", "0.4", 0.10, 0.02),
                             ("B0n", "none", 0.9, 0.0), ("B0f", "none", 0.95, 0.1)]:
            rows.append({"model": m, "arm": arm, "v": v, "r": r, "k": k})
    cf = pd.DataFrame(rows)
    df = pd.DataFrame([{"model": m, "arm": a, "v": v, "category": "pay", "items_before": 10, "items_after": 0,
                        "partial_to_exact": 0, "partial_before": 5, "surv_exact_form_not_hit": 0, "surv_no_exact_form": 0,
                        "untested": 0, "ambiguity_skips": 0} for m in pilot.WORLDS for a in ("HLx", "HLw", "HLxd")
                       for v in ("0.7", "0.4")])
    uf = pd.DataFrame([{"model": m, "arm": a, "user": f"D{i:03d}", "any_new": a == "B0f", "any_write": False}
                       for m in pilot.WORLDS for a in ("B0n", "B7", "B0f") for i in range(30)])
    out = pilot.pilot_rules(cf, df, uf, {"all_pass": True, "failed": []})
    assert out["rule5_margins"]["smallest_residual_gap"] == pytest.approx(0.23)
    assert out["rule5_margins"]["m3"] == 0.11                   # half of 0.23, rounded down
    assert out["rule5_margins"]["smallest_kept_gap"] == pytest.approx(0.10)
    assert out["rule5_margins"]["m4"] == 0.05                   # half of the B8 gap
    assert not out["rule2_method_needed"]["stop"]               # B8 matches the copies left but loses kept facts
    assert out["decision"]["decision"] == "go" and out["frozen"]["method"] == "HLxd"
    assert out["frozen"]["descriptor_categories"] == ["employer", "health"]
    assert out["rule1_channel"]["narrow_motivation"] is True


def test_markers_carry_the_fingerprint(dry, monkeypatch):
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pilot.marker("phase1").write_text('{"done": "old run"}')
    assert not pilot.is_done("phase1")
    pilot.marker("phase1").write_text(json.dumps({"done": "x", "fingerprint": config.pilot_fingerprint()}))
    assert pilot.is_done("phase1")
    monkeypatch.setattr(config, "PILOT_RUN_VERSION", "99")
    assert not pilot.is_done("phase1")
