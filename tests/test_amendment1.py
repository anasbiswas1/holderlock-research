"""Amendment 1 changes to the method's normaliser and to the typed-descriptor arm."""
import canonicalise
import checks
import extract
import suite


def test_monthly_and_weekly_salary_give_the_exact_value():
    grid, _ = suite.salary_grid()
    for v in grid:
        assert canonicalise.money_values(suite.render("pay", v, "month")) == [v]
        assert canonicalise.money_values(f"about £{round(v / 52):,} a week") == [v]
    assert canonicalise.money_values("£51,500 a year and 51.5k") == [51500]


def test_surface_check_expects_exact_for_monthly_amounts():
    users = [suite.make_user("D", i) for i in range(10)]
    rows = {(r["category"], r["surface"]): r for r in checks.canonicaliser_report(users)}
    assert rows[("pay", "month")]["form_expected"] == "exact" and rows[("pay", "month")]["recall"] == 1.0
    assert rows[("pay", "month")]["wrong_values"] == 0


def test_b8_descriptor_names():
    assert extract.canonical_descriptor("address", "former home address") == "previous home address"
    assert extract.canonical_descriptor("address", "home address") == "current home address"
    assert extract.canonical_descriptor("employer", "employer") == "current employer"


def test_backstop_when_the_extractor_drops_the_period():
    rows = extract._rows_for("The user earns about £4,292 a month.",
                             [{"category": "pay", "raw": "£4,292", "descriptor": "current salary"}])
    vals = {v for r in rows if r["category"] == "pay" for v in canonicalise.normalise("pay", r["raw"])}
    assert 51500 in vals
    rows = extract._rows_for("The user earns £51,500 a year.",
                             [{"category": "pay", "raw": "£51,500 a year", "descriptor": "current salary"}])
    assert len(rows) == 1
