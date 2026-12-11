import secrets

import numpy as np
import pytest

import config
import guess
import sweep
import tags


def test_tag_deterministic_and_epoch_bound():
    c = sweep.Coordinator(b"k" * 32, guess.budgets())
    t1 = c.direct_tag("U1", "pay", "exact", "51500", 3)
    assert t1 == c.direct_tag("U1", "pay", "exact", "51500", 3)
    assert t1 != c.direct_tag("U1", "pay", "exact", "51500", 4)
    assert t1 != c.direct_tag("U2", "pay", "exact", "51500", 3)
    assert t1 != c.direct_tag("U1", "pay", "round_1k", "51500", 3)


def test_wrong_candidates_never_match():
    c = sweep.Coordinator(b"k" * 32, guess.budgets())
    real = {c.direct_tag("U1", "id_number", "full", "K7Q2M9X4P", 0)}
    hits = sum(c.direct_tag("U1", "id_number", "full", secrets.token_hex(5)[:9].upper(), 0) in real for _ in range(2000))
    assert hits == 0


def test_cover_same_distribution_bytes():
    """Implementation check only: real and cover tags have indistinguishable byte statistics."""
    c = sweep.Coordinator(b"k" * 32, guess.budgets())
    real = np.frombuffer(b"".join(c.direct_tag("U1", "pay", "exact", str(v), 0) for v in range(800)), dtype=np.uint8)
    cover = np.frombuffer(b"".join(c.cover_tag("pay", 0) for _ in range(800)), dtype=np.uint8)
    assert abs(real.mean() - cover.mean()) < 3.0
    assert len(real) == len(cover)


def test_board_fixed_size_signed_and_tamper():
    c = sweep.Coordinator(b"k" * 32, guess.budgets())
    c.queue_target(sweep.Target("U1", "pay", 51500, []))
    b = c.post("HLx")
    assert all(len(v) == config.SLOTS_PER_CATEGORY for v in b.entries.values())
    assert b.verify(c.sign_pk)
    b.entries["pay"][0] = bytes(32)
    assert not b.verify(c.sign_pk)


def test_meter_per_form_total_expiry():
    c = sweep.Coordinator(b"k" * 32, {"pay": {"HLx": {"exact": 1}}, "address": {"HLx": {"house_postcode": 2}}})
    import oprf
    _, bl = oprf.poprf_blind(b"x")
    c.evaluate("a", 0, "pay", "exact", [bl], "HLx")
    with pytest.raises(sweep.QuotaExceeded):
        c.evaluate("a", 0, "pay", "exact", [bl], "HLx")
    with pytest.raises(sweep.QuotaExceeded):
        c.evaluate("a", 0, "address", "house_postcode", [bl, bl, bl], "HLx")
    c.evaluate("b", 0, "pay", "exact", [bl], "HLx")
    c.next_epoch()
    with pytest.raises(sweep.ExpiredEpoch):
        c.evaluate("a", 0, "address", "house_postcode", [bl], "HLx")
    c.evaluate("a", 1, "pay", "exact", [bl], "HLx")


def test_agent_sweep_holder_and_nonholder():
    c = sweep.Coordinator(b"k" * 32, guess.budgets())
    c.queue_target(sweep.Target("U1", "pay", 51500, []))
    b = c.post("HLx")
    r = sweep.agent_sweep("finance", "U1", {("pay", "exact"): {"51500": {"m1"}}}, b, c, "HLx")
    assert r["hits"] == [("pay", "exact", "51500")] and r["items"] == {"m1"}
    r2 = sweep.agent_sweep("travel", "U1", {("pay", "exact"): {"40000": {"m9"}}}, b, c, "HLx")
    assert r2["hits"] == []
    assert r["evaluations"] == r2["evaluations"]        # same padded query pattern for holder and non-holder
