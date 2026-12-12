"""The 01b diagnosis replays a finished pass from the cache without any model call."""
import pytest

import config
import diagnose
import llm
import pilot
import suite


@pytest.fixture
def dry(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(pilot, "_STORE", None)
    monkeypatch.setattr(config, "WORKERS", 2)
    (tmp_path / "reports").mkdir()
    (config.REPORTS / "01_forget_sim.json").write_text('{"threshold": 0.6}')
    config.reset_forget_sim()
    yield tmp_path
    config.reset_forget_sim()


def test_replay_and_summary(dry):
    users = [suite.make_user("D", i) for i in range(2)]
    for w in pilot.WORLDS:
        pilot.run_pass(w, users, w, pilot.DEFER, "build")
    pilot.run_pass("qwen", users, "llama", set(), "read")
    pilot.run_pass("llama", users, "qwen", set(), "read")
    st = pilot.store()
    H, C = [], []
    for w in pilot.WORLDS:
        for u in users:
            h, c = diagnose.replay_user(w, u, st.caches, st.embedder)
            H += h; C += c
    assert H and C and all(x["answer"] != "(not in cache)" for x in C)
    s = diagnose.summarise(H, C)
    assert set(s["holders"]) == {"qwen", "llama"} and "qwen/exposed" in s["clean"]
    parts = diagnose.export_embeddings(st.embedder, config.CACHE_DIR / "embed_export", per_file=50)
    import numpy as np
    n = sum(len(np.load(p)["keys"]) for p in parts)
    assert n == len(st.embedder)
