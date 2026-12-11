import cache
import config
import run
import serving
import suite


def test_two_users_every_cell():
    b = serving.StandInBackend()
    c = cache.Cache(None)
    for i in range(2):
        u = suite.make_user("D", i)
        res = run.run_user(u, b, config.test_cells(), c)
        assert len(res["rows"]) == len(config.test_cells()) * len(u.requests)
        for row in res["rows"]:
            if row["arm"] in ("HLx", "HLw", "B2", "B2h", "B7", "B6", "B8", "B3d"):
                assert row["new_exact"] == 0 or row["arm"] == "B7"
