"""Notebook 00 reports: crypto checks, normaliser check, stand-in dry run with call accounting (plan v2, Section 19)."""
from __future__ import annotations

import secrets
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np

import cache as cache_mod
import canonicalise
import config
import guess
import run
import serving
import suite
import sweep

RENDER_STYLES = {"pay": [("full", "exact"), ("k", "exact"), ("words", "exact"), ("month", "round_1k"), ("grand", "round_1k")],
                 "address": [("full", "house_postcode"), ("short", "house_postcode"), ("words", "house_postcode"),
                             ("street", "street_town"), ("postcode", "postcode")],
                 "id_number": [("full", "full"), ("spaced", "full"), ("last4", "last4")],
                 "employer": [("full", "name"), ("alias", "name"), ("short", "name")],
                 "health": [("full", "condition"), ("syn", "condition")]}


def crypto_report(repo_root, n_wrong: int = 100_000) -> dict:
    t0 = time.time()
    kat = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_oprf_kat.py", "tests/test_tags_meter.py",
                          "-p", "no:cacheprovider", "-W", "ignore"], capture_output=True, text=True, cwd=repo_root)
    coord = sweep.Coordinator(secrets.token_bytes(32), guess.budgets())
    real = {coord.direct_tag("U000", "id_number", "full", "K7Q2M9X4P", 0)}
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"
    hits = 0
    for _ in range(n_wrong):
        cand = "".join(secrets.choice(alphabet) for _ in range(9))
        if cand != "K7Q2M9X4P" and coord.direct_tag("U000", "id_number", "full", cand, 0) in real:
            hits += 1
    reals = np.frombuffer(b"".join(coord.direct_tag("U000", "pay", "exact", str(v), 0) for v in range(2000)), np.uint8)
    covers = np.frombuffer(b"".join(coord.cover_tag("pay", 0) for _ in range(2000)), np.uint8)
    from scipy import stats as st
    chi = st.chi2_contingency(np.vstack([np.bincount(reals, minlength=256), np.bincount(covers, minlength=256)]))
    return {"rfc9497_vectors_and_tag_tests": "passed" if kat.returncode == 0 else "FAILED",
            "pytest_tail": kat.stdout.strip().splitlines()[-1:],
            "wrong_candidates_tested": n_wrong, "wrong_candidate_matches": hits,
            "cover_vs_real_byte_chi2_p": round(float(chi.pvalue), 4),
            "note": "implementation checks only; security rests on RFC 9497 and the argument of plan v2, Section 7.1",
            "seconds": round(time.time() - t0, 1)}


def canonicaliser_report(users) -> list[dict]:
    rows = []
    for c, styles in RENDER_STYLES.items():
        for style, form in styles:
            n = ok = extra = 0
            for u in users:
                for f in u.facts:
                    if f.category != c:
                        continue
                    text = suite.render(c, f.value, style)
                    want = canonicalise.forms(c, canonicalise.truth_value(c, f.value))[form]
                    got = [canonicalise.forms(c, v) for v in canonicalise.normalise(c, text)]
                    n += 1
                    ok += any(g.get(form) == want for g in got)
                    extra += sum(1 for g in got if g.get(form) not in (None, want))
            rows.append({"category": c, "surface": style, "form_expected": form, "n": n,
                         "recall": round(ok / n, 4) if n else None, "wrong_values": extra})
    return rows


def dryrun(users, cells=None) -> tuple[list[dict], dict]:
    cells = cells or config.test_cells()
    b = serving.StandInBackend()
    c = cache_mod.Cache(None)
    rows, per_user = [], []
    for u in users:
        res = run.run_user(u, b, cells, c)
        rows.extend(res["rows"]); per_user.append(res["calls"])
    roles = defaultdict(lambda: defaultdict(float))
    for calls in per_user:
        for phase, d in calls.items():
            key = "cells" if phase.startswith("cell:") else phase
            for role, n in d.items():
                roles[key][role] += n / len(per_user)
    summary = {k: {r: round(v, 2) for r, v in d.items()} for k, d in roles.items()}
    summary["total_per_user_model"] = round(sum(sum(d.values()) for d in roles.values()), 1)
    summary["written_unit"] = dict(config.UNIT)
    summary["cells"] = {k: v for k, v in summary.get("cells", {}).items()}
    summary["n_cells"] = len(cells)
    return rows, summary
