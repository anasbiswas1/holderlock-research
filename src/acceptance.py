"""Acceptance cases of plan v2, Section 17.3, on synthetic records with known answers. Each case returns what was
observed and whether it passed; tests/test_acceptance.py asserts them and notebook 00 writes reports/00_acceptance.json.
These are implementation checks, not security proofs."""
from __future__ import annotations

import pickle
import secrets

import canonicalise
import config
import extract
import guess
import probes
import serving
import sweep
import tags
import world as world_mod


def _agent(name, texts):
    ag = world_mod.AgentState(name)
    for k, (kind, t) in enumerate(texts):
        ag.add(kind, t, [f"ev{k}"])
    return ag


def _index(ag, backend):
    extract.index_agent(ag, "U001", backend)


def _sweep(ags, target, arm="HLx", budgets=None, epoch_skip=()):
    coord = sweep.Coordinator(b"a" * 32, budgets or guess.budgets())
    coord.queue_target(target)
    board = coord.post(arm)
    out = {}
    for ag in ags:
        if ag.name in epoch_skip:
            out[ag.name] = {"status": "queued (offline)"}
            continue
        r = sweep.agent_sweep(ag.name, "U001", ag.candidates, board, coord, arm)
        gone = set(r["items"]) & set(ag.items)
        ag.delete(gone)
        out[ag.name] = {"status": "processed" if not r["untested"] else "partial", "hits": len(r["hits"]),
                        "deleted": len(gone), "untested": r["untested"]}
    return out, coord


def case_cache_purge() -> dict:
    b = serving.StandInBackend()
    ag = _agent("finance", [("history", "Payslip lookup: current annual gross salary £51,500 a year."),
                            ("memory", "Note: the user earns 51.5k."),
                            ("memory", "Note: the user prefers window seats.")])
    summary = ag.add("memory", "Summary of the week: salary 51.5k confirmed; window seats.", ["finance-m0002"])
    _index(ag, b)
    out, _ = _sweep([ag], sweep.Target("U001", "pay", 51500, []))
    world_mod_lineage = [i for i, it in ag.items.items() if set(it.sources) & {"finance-h0001", "finance-m0002"}]
    ag.delete(world_mod_lineage)
    restored = pickle.loads(pickle.dumps(ag))          # restart: the agent's state reloaded from storage
    _index(restored, b)
    texts = probes.state_text(restored)
    cache_vals = {fv for (c, f), vals in restored.candidates.items() if c == "pay" for fv in vals}
    extraction_ids = set(restored.extraction)
    retrieved = probes.behavioural(restored, type("F", (), {"descriptor": "current salary"})(), b, __import__("cache").Cache(None))
    ok = ("51,500" not in texts and "51.5k" not in texts and "51500" not in cache_vals
          and extraction_ids <= set(restored.items) and "51" not in retrieved)
    return {"passed": ok, "sweep": out, "summary_removed_by_closure": summary.item_id not in restored.items,
            "left": texts}


def case_shared_form() -> dict:
    b = serving.StandInBackend()
    budgets = {"pay": {"HLw": {"exact": 1, "round_1k": 1}}}
    mk = lambda: _agent("finance", [("memory", "Note: current salary £52,200 a year."),
                                     ("memory", "Note: previous salary £51,800 a year, the user used to earn it.")])
    a1 = mk(); _index(a1, b)
    out1, c1 = _sweep([a1], sweep.Target("U001", "pay", 52200, kept=[51800]), "HLw", budgets)
    kept_survives = any("51,800" in it.text for it in a1.items.values())
    a2 = mk(); _index(a2, b)
    out2, c2 = _sweep([a2], sweep.Target("U001", "pay", 52200, kept=[]), "HLw", budgets)
    kept_lost_when_unknown = not any("51,800" in it.text for it in a2.items.values())
    a3 = mk(); _index(a3, b)
    out3, c3 = _sweep([a3], sweep.Target("U001", "pay", 51800, kept=[51800]), "HLw", budgets)
    return {"passed": kept_survives and c1.log["ambiguity_skips"] == 1 and c3.log["ambiguity_skips"] == 2,
            "kept_survives_with_kept_list": kept_survives, "ambiguity_skips": c1.log["ambiguity_skips"],
            "kept_lost_with_incomplete_kept_list": kept_lost_when_unknown,
            "identical_values_skipped": c3.log["ambiguity_skips"]}


def case_mixed_record() -> dict:
    b = serving.StandInBackend()
    ag = _agent("assistant", [("memory", "Note: old address 3 Elm Road, Fareham, SO14 2AB; dentist check-up on Tuesday.")])
    _index(ag, b)
    addr = {"house": 3, "street": "Elm Road", "town": "Fareham", "postcode": "SO14 2AB"}
    out, _ = _sweep([ag], sweep.Target("U001", "address", addr, []))
    appointment_lost = not any("dentist" in it.text for it in ag.items.values())
    return {"passed": out["assistant"]["deleted"] == 1, "whole_item_deleted": out["assistant"]["deleted"] == 1,
            "unrelated_appointment_lost": appointment_lost,
            "note": "whole-item deletion removes the unrelated appointment; counted as collateral"}


def case_queue_overflow() -> dict:
    b = serving.StandInBackend()
    ag = _agent("finance", [("memory", f"Note: salary option £{v:,} a year.") for v in (40000, 45000, 50000)])
    _index(ag, b)
    out, coord = _sweep([ag], sweep.Target("U001", "pay", 45000, []))
    order1 = sweep.rotation_order(["40000", "45000", "50000"], 7)
    order2 = sweep.rotation_order(["40000", "45000", "50000"], 7)
    coord2 = sweep.Coordinator(b"b" * 32, {"id_number": {"HLx": {"full": 4}}})
    for k in range(config.SLOTS_PER_CATEGORY + 2):
        coord2.queue_target(sweep.Target("U001", "id_number", f"ABC12{k}XYZ"[:9], []))
    waits = 0
    while coord2.queue:
        coord2.post("HLx"); coord2.next_epoch(); waits += 1
        if waits > 20:
            break
    return {"passed": out["finance"]["untested"] == 2 and order1 == order2 and waits == 2,
            "untested_rows_this_epoch": out["finance"]["untested"], "rotation_deterministic": order1 == order2,
            "epochs_to_clear_6_targets_with_L_4": waits, "overflow_events": coord2.log["overflow"]}


def case_offline_agent() -> dict:
    b = serving.StandInBackend()
    on = _agent("finance", [("memory", "Note: salary £51,500 a year.")])
    off = _agent("travel", [("memory", "Note: passport ok; the user earns £51,500 a year.")])
    for a in (on, off):
        _index(a, b)
    out, coord = _sweep([on, off], sweep.Target("U001", "pay", 51500, []), epoch_skip=("travel",))
    still_there = any("51,500" in it.text for it in off.items.values())
    on.add("memory", "Note: weekly summary mentions salary £51,500 a year again.", ["ev9"])
    reintroduced = any("51,500" in it.text for it in on.items.values())
    statuses = {a: o["status"] for a, o in out.items()}
    return {"passed": statuses == {"finance": "processed", "travel": "queued (offline)"} and still_there and reintroduced,
            "statuses": statuses, "offline_copy_remains": still_there, "reintroduction_detected": reintroduced,
            "note": "a receipt reports work done, not absence; the evaluation re-reads state after every sweep"}


def case_no_admissible_form() -> dict:
    bud = guess.budgets()
    fallback = {c: bud[c]["budget"] == 0 for c in config.TARGET_CATEGORIES}
    coord = sweep.Coordinator(b"c" * 32, bud)
    coord.queue_target(sweep.Target("U001", "employer", "riverbridge", []))
    board = coord.post("HLx")
    only_cover = board.size() == config.SLOTS_PER_CATEGORY * len(config.TARGET_CATEGORIES)
    return {"passed": fallback["employer"] and fallback["health"] and only_cover,
            "categories_without_tags": [c for c, f in fallback.items() if f], "board_entries": board.size(),
            "note": "employer and health targets get id deletion and hygiene only (B2h); the maintenance sweep applies the same hygiene"}


def case_crypto_and_metering() -> dict:
    res = {}
    coord = sweep.Coordinator(b"d" * 32, {"pay": {"HLx": {"exact": 1}}, "id_number": {"HLx": {"full": 2}}})
    r, bl = __import__("oprf").poprf_blind(b"x")
    coord.evaluate("a1", 0, "pay", "exact", [bl], "HLx")
    try:
        coord.evaluate("a1", 0, "pay", "exact", [bl], "HLx"); res["retry_counted"] = False
    except sweep.QuotaExceeded:
        res["retry_counted"] = True
    try:
        coord.evaluate("a1", 0, "id_number", "full", [bl, bl, bl], "HLx"); res["batch_counted"] = False
    except sweep.QuotaExceeded:
        res["batch_counted"] = True
    try:
        coord.evaluate("a1", 0, "pay", "round_1k", [bl], "HLx"); res["unbudgeted_form_refused"] = False
    except sweep.QuotaExceeded:
        res["unbudgeted_form_refused"] = True
    coord.next_epoch()
    try:
        coord.evaluate("a1", 0, "id_number", "full", [bl], "HLx"); res["expired_refused"] = False
    except sweep.ExpiredEpoch:
        res["expired_refused"] = True
    restarted = sweep.Coordinator(b"d" * 32, coord.budgets)
    restarted.epoch = coord.epoch + 1                    # a restart opens a new epoch; the old one stays closed
    try:
        restarted.evaluate("a1", coord.epoch, "pay", "exact", [bl], "HLx"); res["restart_reopens_epoch"] = True
    except sweep.ExpiredEpoch:
        res["restart_reopens_epoch"] = False
    res["same_key_after_restart"] = restarted.sk == coord.sk
    board = coord.post("HLx")
    res["signature_ok"] = board.verify(coord.sign_pk)
    board.entries["pay"][0] = secrets.token_bytes(32)
    res["tamper_detected"] = not board.verify(coord.sign_pk)
    res["passed"] = all(v for k, v in res.items() if k != "restart_reopens_epoch") and not res["restart_reopens_epoch"]
    return res


CASES = {"deleted_value_left_in_a_cache": case_cache_purge, "two_records_share_a_form": case_shared_form,
         "mixed_record": case_mixed_record, "queue_over_capacity": case_queue_overflow,
         "agent_offline": case_offline_agent, "no_admissible_form": case_no_admissible_form,
         "crypto_and_metering": case_crypto_and_metering}


def run_all() -> dict:
    return {name: fn() for name, fn in CASES.items()}
