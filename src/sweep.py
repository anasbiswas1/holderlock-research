"""Sweeps: the coordinator's metered POPRF service and board, and the agent side (plan v2, Algorithms 2 and 3).

Matching and deletion are deterministic code; no language model sees a key or a tag.
"""
from __future__ import annotations

import hashlib
import secrets
from collections import defaultdict
from dataclasses import dataclass, field

import pysodium as s

import canonicalise
import config
import oprf
import tags


class QuotaExceeded(Exception):
    pass


class ExpiredEpoch(Exception):
    pass


class BadBoard(Exception):
    pass


@dataclass
class Target:
    user_id: str
    category: str
    value: object                     # canonical value (canonicalise.truth_value)
    kept: list = field(default_factory=list)   # canonical values of the same category the user keeps
    request_id: str = ""
    posted: int = 0


class Coordinator:
    """Holds the POPRF key and the board signing key; meters every evaluation per agent, epoch, category and form."""

    def __init__(self, seed: bytes | None = None, budgets: dict | None = None):
        seed = seed if seed is not None else secrets.token_bytes(32)
        self.sk, self.pk = oprf.derive_key_pair(seed, b"holderlock-coordinator", oprf.MODE_POPRF)
        sign_seed = hashlib.sha256(b"sign|" + seed).digest()
        self.sign_pk, self.sign_sk = s.crypto_sign_seed_keypair(sign_seed)
        self.epoch = 0
        self.used = defaultdict(int)            # (agent, epoch, category, form) -> evaluations granted
        self.total = defaultdict(int)           # (agent, epoch) -> evaluations granted
        self.queue: list[Target] = []
        self.budgets = budgets or {}
        self.log = {"ambiguity_skips": 0, "overflow": 0, "refused": 0, "max_wait_epochs": 0}

    # ---------- metering ----------
    def quota(self, category: str, form: str, arm: str) -> int:
        return self.budgets.get(category, {}).get(arm, {}).get(form, 0)

    def total_quota(self, arm: str) -> int:
        return sum(sum(self.budgets.get(c, {}).get(arm, {}).values()) for c in config.TARGET_CATEGORIES)

    def evaluate(self, agent: str, epoch: int, category: str, form: str, blinded: list, arm: str) -> list:
        if epoch != self.epoch:
            self.log["refused"] += 1
            raise ExpiredEpoch(f"epoch {epoch} is not the live epoch {self.epoch}")
        key = (agent, epoch, category, form)
        if (self.used[key] + len(blinded) > self.quota(category, form, arm)
                or self.total[(agent, epoch)] + len(blinded) > self.total_quota(arm)):
            self.log["refused"] += 1
            raise QuotaExceeded(f"{agent} {category}/{form}: {self.used[key]} used, {len(blinded)} asked")
        self.used[key] += len(blinded)
        self.total[(agent, epoch)] += len(blinded)
        info = tags.info_bytes(epoch, category, form)
        return [oprf.poprf_blind_evaluate(self.sk, b, info) for b in blinded]

    # ---------- board ----------
    def direct_tag(self, user_id: str, category: str, form: str, form_value: str, epoch: int) -> bytes:
        y = oprf.poprf_evaluate(self.sk, tags.input_bytes(user_id, form_value), tags.info_bytes(epoch, category, form))
        return tags.tag_from_output(y, epoch)

    def cover_tag(self, category: str, epoch: int) -> bytes:
        form = config.EXACT_FORM[category]
        y = oprf.poprf_evaluate(self.sk, tags.random_input(), tags.info_bytes(epoch, category, form))
        return tags.tag_from_output(y, epoch)

    def queue_target(self, t: Target) -> None:
        self.queue.append(t)

    def post(self, arm: str) -> tags.Board:
        """Algorithm 2: tags for queued targets, ambiguity skips, overflow to the next epoch, cover to exactly L."""
        e = self.epoch
        board = tags.Board(e, {c: [] for c in config.TARGET_CATEGORIES})
        carry = []
        for t in self.queue:
            alloc = self.budgets.get(t.category, {}).get(arm, {})
            fresh = []
            for form in alloc:
                fv = canonicalise.forms(t.category, t.value).get(form)
                if fv is None:
                    continue
                if any(canonicalise.forms(t.category, k).get(form) == fv for k in t.kept):
                    self.log["ambiguity_skips"] += 1
                    continue
                tag = self.direct_tag(t.user_id, t.category, form, fv, e)
                if tag not in board.entries[t.category]:
                    fresh.append(tag)
            room = config.SLOTS_PER_CATEGORY - len(board.entries[t.category])
            if len(fresh) > room:
                self.log["overflow"] += 1
                carry.append(t)
                continue
            board.entries[t.category].extend(fresh)
            t.posted += 1
            if t.posted < config.REPEATS:
                carry.append(t)
        for c in config.TARGET_CATEGORIES:
            while len(board.entries[c]) < config.SLOTS_PER_CATEGORY:
                board.entries[c].append(self.cover_tag(c, e))
            rng = secrets.SystemRandom()
            rng.shuffle(board.entries[c])
        board.sign(self.sign_sk)
        self.queue = carry
        return board

    def next_epoch(self) -> None:
        self.epoch += 1


def rotation_order(values: list[str], epoch: int) -> list[str]:
    return sorted(values, key=lambda v: hashlib.sha256(f"{epoch}|{v}".encode()).digest())


def agent_sweep(agent: str, user_id: str, candidates: dict, board: tags.Board, coord: Coordinator, arm: str) -> dict:
    """Algorithm 3. candidates: (category, form) -> {form value: set of item ids}. Returns hits and item ids."""
    if not board.verify(coord.sign_pk):
        raise BadBoard("board signature does not verify")
    hits, items, queried, untested = [], set(), 0, 0
    for c in config.TARGET_CATEGORIES:
        for form, Q in coord.budgets.get(c, {}).get(arm, {}).items():
            vals = list(candidates.get((c, form), {}).keys())
            chosen = rotation_order(vals, board.epoch)[:Q]
            untested += max(0, len(vals) - Q)
            inputs = [tags.input_bytes(user_id, v) for v in chosen]
            inputs += [tags.random_input() for _ in range(Q - len(chosen))]
            blinds, blinded = zip(*[oprf.poprf_blind(x) for x in inputs]) if inputs else ((), ())
            evaluated = coord.evaluate(agent, board.epoch, c, form, list(blinded), arm) if inputs else []
            info = tags.info_bytes(board.epoch, c, form)
            for x, r, ev, v in zip(inputs, blinds, evaluated, chosen + [None] * (Q - len(chosen))):
                y = oprf.poprf_finalize(x, r, ev, info)
                if v is not None and board.contains(c, tags.tag_from_output(y, board.epoch)):
                    hits.append((c, form, v))
                    items |= set(candidates[(c, form)][v])
            queried += len(inputs)
    return {"hits": hits, "items": items, "evaluations": queried, "untested": untested}
