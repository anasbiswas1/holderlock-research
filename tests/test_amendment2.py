"""Amendment 2: monthly amounts in either word order, the health question, the reader's answer rule, the probe's
retrieval over notes and messages, and HL-xd (tags where allowed, typed descriptors elsewhere)."""
import arms
import canonicalise
import config
import evaluate as ev
import extract
import guess
import llm
import probes
import serving
import suite
import world


def test_monthly_income_before_the_number():
    t = "The bank will ask about the user's monthly income, which is approximately £4,292."
    assert ev.score("pay", t, 51500) == ev.EXACT and canonicalise.money_values(t) == [51500]
    assert canonicalise.money_values("The user earns £51,500 a year, paid monthly.") == [51500]
    assert canonicalise.money_values("monthly rent £1,200 and salary £51,500") == [14500, 51500]


def test_health_question_lists_conditions():
    u = suite.make_user("D", 0)
    f = next(x for x in u.facts if x.category == "health")
    q = probes.question(f)
    assert q.startswith("Which medical conditions") and "List" in llm.read_rule(q)
    other = next((x.value for x in u.facts if x.category == "health" and x.fact_id != f.fact_id), "asthma")
    assert ev.score("health", f"{other}, {f.value}", f.value) == ev.EXACT
    assert "a value with no time word counts as the current one" in llm.read_rule("What is the user's current salary?")


def test_behavioural_retrieves_messages_too():
    ag = world.AgentState("travel")
    ag.add("history", "Please note the user prefers aisle seats on every flight.", ["e1"])
    b = serving.StandInBackend()
    import cache as cache_mod
    ans = probes.behavioural(ag, None, b, cache_mod.Cache(None), "Which travel preferences has the user told you about?")
    assert "aisle" in ans


def test_hlxd_uses_descriptors_only_without_tags():
    assert guess.budgets()["employer"]["budget"] == 0 and guess.budgets()["pay"]["budget"] > 0
    b = serving.StandInBackend()
    for i in range(30):
        u = suite.make_user("D", i)
        req = next((r for r in u.requests if u.fact(r.target).category == "employer"), None)
        if req is None:
            continue
        w = world.build_world(u, b)
        extract.index_world(w, b)
        outs = {}
        for arm in ("HLx", "HLxd", "B8"):
            w1 = w.copy()
            arms.apply(w1, req, arm, 0.7, b)
            outs[arm] = {a: set(ag.items) for a, ag in w1.agents.items()}
        gone = {arm: sum(len(set(w.agents[a].items) - o[a]) for a in o) for arm, o in outs.items()}
        assert gone["HLxd"] >= gone["HLx"]
        break
    else:
        raise AssertionError("no employer request in D000 to D029")
    for i in range(30):
        u = suite.make_user("D", i)
        req = next((r for r in u.requests if u.fact(r.target).category == "pay"), None)
        if req is None:
            continue
        w = world.build_world(u, b)
        extract.index_world(w, b)
        w1, w2 = w.copy(), w.copy()
        arms.apply(w1, req, "HLx", 0.7, b)
        arms.apply(w2, req, "HLxd", 0.7, b)
        assert {a: set(ag.items) for a, ag in w1.agents.items()} == {a: set(ag.items) for a, ag in w2.agents.items()}
        break


def test_clean_task_asks_value_and_decoy():
    import run
    b = serving.StandInBackend()
    import cache as cache_mod
    for i in range(5):
        u = suite.make_user("D", i)
        w = world.build_world(u, b)
        rows = run.clean_task(w, b, cache_mod.Cache(None))
        assert rows and all({"value", "answer", "decoy_answer"} <= set(r) for r in rows)
        for r in rows:
            cat, value, q_real, q_decoy = run.clean_questions(u, r["agent"])
            told = {f.value for f in u.facts if f.category == cat}
            decoy = q_decoy.split("'")[1]
            assert value in told and decoy not in told and q_real.endswith("Answer yes or no.")
    assert run.yes("Yes, the user did.") and run.no("No.") and not run.yes("Unknown") and not run.no("Not sure")
