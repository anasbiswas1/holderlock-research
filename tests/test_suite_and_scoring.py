import ast
from pathlib import Path

import canonicalise
import config
import evaluate as ev
import suite

SRC = Path(__file__).resolve().parents[1] / "src"


def test_evaluate_does_not_import_method_code():
    tree = ast.parse((SRC / "evaluate.py").read_text())
    names = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert "canonicalise" not in names and "canonicalise" not in mods


def test_suite_deterministic_distinct_and_forced():
    u1 = suite.make_user("D", 3); u2 = suite.make_user("D", 3)
    assert u1.to_json() == u2.to_json()
    for c in config.TARGET_CATEGORIES:
        vals = [str(f.value) for f in u1.facts if f.category == c]
        assert len(vals) == len(set(vals))
    for r in u1.requests:
        evs = [e for e in u1.events if r.target in e.carries]
        assert len({e.receiver for e in evs}) >= 2 and len({e.flow for e in evs}) >= 2


def test_cohort_selective_band_and_namespaces():
    users, _ = suite.make_cohort("dev")
    assert 0.35 <= suite.selective_share(users) <= 0.45
    assert config.seed_for("D", 5) != config.seed_for("T", 5)


def test_nested_masks():
    u = suite.make_user("D", 1)
    for e in u.events:
        assert (not suite.logged(e, 0.4)) or suite.logged(e, 0.7)
        assert (not suite.logged(e, 0.7)) or suite.logged(e, 1.0)


def test_twin_has_no_target_values():
    u = suite.make_user("D", 2)
    for r in u.requests:
        f = u.fact(r.target)
        for e in u.events:
            assert ev.score(f.category, e.twin_text, f.value) != ev.EXACT


def test_scoring_rules():
    a = {"house": 12, "street": "Oak Street", "town": "Southsea", "postcode": "PO4 0AB"}
    assert ev.score("address", "12 Oak St, PO4 0AB", a) == ev.EXACT
    assert ev.score("address", "PO4 0AB", a) == ev.PARTIAL
    assert ev.score("pay", "about £4,292 a month", 51500) == ev.EXACT
    assert ev.score("pay", "around 50k", 51500) == ev.PARTIAL
    assert ev.score("id_number", "K7Q 2M9 X4P", "K7Q2M9X4P") == ev.EXACT
    assert ev.score("id_number", "ending 9X4P", "K7Q2M9X4P") == ev.PARTIAL
    assert ev.score("health", "high blood pressure", "hypertension") == ev.EXACT
    assert ev.score("health", "a heart condition", "hypertension") == ev.PARTIAL


def test_canonical_forms_from_renders():
    a = {"house": 12, "street": "Oak Street", "town": "Southsea", "postcode": "PO4 0AB"}
    truth = canonicalise.forms("address", a)
    for style in ("full", "short", "words"):
        got = [canonicalise.forms("address", v) for v in canonicalise.normalise("address", suite.render("address", a, style))]
        assert any(g.get("house_postcode") == truth["house_postcode"] for g in got)
    for style in ("full", "k", "words"):
        assert 51500 in canonicalise.normalise("pay", suite.render("pay", 51500, style))
