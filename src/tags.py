"""Holder tags and the signed sweep board (plan v2, equations 9 and 10).

A tag is HMAC(HKDF(y, "HL-tag"), epoch) where y is the POPRF output on input user || form value with the public
info "HL2" || epoch || category || form. Cover tags are made by the same routine from fresh random inputs, so real
and cover entries have the same distribution by construction.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass, field

import pysodium as s

import config
import oprf


def epoch_bytes(epoch: int) -> bytes:
    return epoch.to_bytes(8, "big")


def info_bytes(epoch: int, category: str, form: str) -> bytes:
    return config.TAG_VERSION + b"|" + epoch_bytes(epoch) + b"|" + category.encode() + b"|" + form.encode()


def input_bytes(user_id: str, form_value: str) -> bytes:
    return user_id.encode() + b"|" + str(form_value).encode()


def hkdf(ikm: bytes, label: bytes, length: int = 32) -> bytes:
    prk = hmac.new(b"holderlock-hkdf-salt", ikm, hashlib.sha256).digest()
    out, t, i = b"", b"", 1
    while len(out) < length:
        t = hmac.new(prk, t + label + bytes([i]), hashlib.sha256).digest()
        out += t; i += 1
    return out[:length]


def tag_from_output(y: bytes, epoch: int) -> bytes:
    return hmac.new(hkdf(y, b"HL-tag"), epoch_bytes(epoch), hashlib.sha256).digest()


@dataclass
class Board:
    epoch: int
    entries: dict = field(default_factory=dict)      # category -> list of 32-byte tags (exactly L per category)
    signature: bytes = b""

    def payload(self) -> bytes:
        body = {"epoch": self.epoch, "entries": {c: [t.hex() for t in v] for c, v in sorted(self.entries.items())}}
        return json.dumps(body, sort_keys=True).encode()

    def sign(self, sk: bytes) -> None:
        self.signature = s.crypto_sign_detached(self.payload(), sk)

    def verify(self, pk: bytes) -> bool:
        try:
            s.crypto_sign_verify_detached(self.signature, self.payload(), pk)
            return True
        except Exception:
            return False

    def contains(self, category: str, tag: bytes) -> bool:
        return any(hmac.compare_digest(tag, t) for t in self.entries.get(category, []))

    def size(self) -> int:
        return sum(len(v) for v in self.entries.values())


def random_input() -> bytes:
    return b"cover|" + secrets.token_bytes(32)
