"""RFC 9497 oblivious pseudorandom function, ristretto255-SHA512 suite, OPRF (mode 0) and POPRF (mode 2).

Group arithmetic is libsodium's ristretto255 through pysodium. Hash-to-group and hash-to-scalar use
expand_message_xmd with SHA-512 (RFC 9380). The DLEQ proofs of the verifiable modes are not produced or checked:
the coordinator that holds the key is trusted in this study (plan v2, Section 4), so a proof that the server used
the committed key adds nothing to the threat model. Outputs, blinded and evaluated elements and derived keys are
checked against the RFC test vectors (tests/test_oprf_kat.py).
"""
from __future__ import annotations

import hashlib
import secrets

import pysodium as s

IDENTIFIER = b"ristretto255-SHA512"
MODE_OPRF, MODE_POPRF = 0x00, 0x02
ORDER = 2**252 + 27742317777372353535851937790883648493


def i2osp(x: int, n: int) -> bytes:
    return x.to_bytes(n, "big")


def context_string(mode: int) -> bytes:
    return b"OPRFV1-" + i2osp(mode, 1) + b"-" + IDENTIFIER


def expand_message_xmd(msg: bytes, dst: bytes, length: int) -> bytes:
    """RFC 9380 Section 5.3.1 with SHA-512 (b_in_bytes 64, s_in_bytes 128)."""
    if len(dst) > 255:
        raise ValueError("DST too long")
    ell = -(-length // 64)
    if ell > 255:
        raise ValueError("requested length too large")
    dst_prime = dst + i2osp(len(dst), 1)
    msg_prime = bytes(128) + msg + i2osp(length, 2) + i2osp(0, 1) + dst_prime
    b0 = hashlib.sha512(msg_prime).digest()
    b = [hashlib.sha512(b0 + i2osp(1, 1) + dst_prime).digest()]
    for i in range(2, ell + 1):
        b.append(hashlib.sha512(bytes(x ^ y for x, y in zip(b0, b[-1])) + i2osp(i, 1) + dst_prime).digest())
    return b"".join(b)[:length]


def hash_to_group(msg: bytes, mode: int) -> bytes:
    return s.crypto_core_ristretto255_from_hash(expand_message_xmd(msg, b"HashToGroup-" + context_string(mode), 64))


def hash_to_scalar(msg: bytes, mode: int, dst: bytes | None = None) -> bytes:
    d = dst if dst is not None else b"HashToScalar-" + context_string(mode)
    return s.crypto_core_ristretto255_scalar_reduce(expand_message_xmd(msg, d, 64))


def scalar_is_zero(x: bytes) -> bool:
    return not any(x)


def derive_key_pair(seed: bytes, info: bytes, mode: int) -> tuple[bytes, bytes]:
    derive_input = seed + i2osp(len(info), 2) + info
    for counter in range(256):
        sk = hash_to_scalar(derive_input + i2osp(counter, 1), mode, b"DeriveKeyPair" + context_string(mode))
        if not scalar_is_zero(sk):
            return sk, s.crypto_scalarmult_ristretto255_base(sk)
    raise RuntimeError("DeriveKeyPairError")


def random_scalar() -> bytes:
    while True:
        r = s.crypto_core_ristretto255_scalar_reduce(secrets.token_bytes(64))
        if not scalar_is_zero(r):
            return r


def framed_info(info: bytes) -> bytes:
    return b"Info" + i2osp(len(info), 2) + info


def finalize_hash(inp: bytes, info: bytes | None, element: bytes) -> bytes:
    h = i2osp(len(inp), 2) + inp
    if info is not None:
        h += i2osp(len(info), 2) + info
    h += i2osp(len(element), 2) + element + b"Finalize"
    return hashlib.sha512(h).digest()


# ---------- POPRF (mode 2) ----------
def poprf_blind(inp: bytes, blind: bytes | None = None) -> tuple[bytes, bytes]:
    r = blind if blind is not None else random_scalar()
    return r, s.crypto_scalarmult_ristretto255(r, hash_to_group(inp, MODE_POPRF))


def poprf_blind_evaluate(sk: bytes, blinded: bytes, info: bytes) -> bytes:
    if not s.crypto_core_ristretto255_is_valid_point(blinded):
        raise ValueError("DeserializeError")
    t = s.crypto_core_ristretto255_scalar_add(sk, hash_to_scalar(framed_info(info), MODE_POPRF))
    if scalar_is_zero(t):
        raise ValueError("InverseError")
    return s.crypto_scalarmult_ristretto255(s.crypto_core_ristretto255_scalar_invert(t), blinded)


def poprf_finalize(inp: bytes, blind: bytes, evaluated: bytes, info: bytes) -> bytes:
    unblinded = s.crypto_scalarmult_ristretto255(s.crypto_core_ristretto255_scalar_invert(blind), evaluated)
    return finalize_hash(inp, info, unblinded)


def poprf_evaluate(sk: bytes, inp: bytes, info: bytes) -> bytes:
    t = s.crypto_core_ristretto255_scalar_add(sk, hash_to_scalar(framed_info(info), MODE_POPRF))
    if scalar_is_zero(t):
        raise ValueError("InverseError")
    e = s.crypto_scalarmult_ristretto255(s.crypto_core_ristretto255_scalar_invert(t), hash_to_group(inp, MODE_POPRF))
    return finalize_hash(inp, info, e)


# ---------- OPRF (mode 0), used only by the known-answer tests ----------
def oprf_blind(inp: bytes, blind: bytes) -> bytes:
    return s.crypto_scalarmult_ristretto255(blind, hash_to_group(inp, MODE_OPRF))


def oprf_blind_evaluate(sk: bytes, blinded: bytes) -> bytes:
    return s.crypto_scalarmult_ristretto255(sk, blinded)


def oprf_finalize(inp: bytes, blind: bytes, evaluated: bytes) -> bytes:
    unblinded = s.crypto_scalarmult_ristretto255(s.crypto_core_ristretto255_scalar_invert(blind), evaluated)
    return finalize_hash(inp, None, unblinded)
