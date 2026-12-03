"""The RNG spec (odtrta/rng.py). These vectors define every document: if one
changes, every document changes, so the spec gets a new name instead."""

import hashlib
import struct

from odtrta.rng import SPEC, Rng, derive

KEY = "odtrta-test"


def test_spec_name():
    assert SPEC == "odtrta-rng-1"


def test_vectors():
    r = Rng(KEY)
    assert [r.u64() for _ in range(5)] == [
        0xA5193954F5C1F366,
        0xC26FDA536E7B9E43,
        0x6F782042C1A99317,
        0x6CFCA148178DE35E,
        0xD69A03F43C009A4B,
    ]
    r = Rng(KEY)
    assert [r.below(10) for _ in range(10)] == [4, 9, 1, 8, 9, 6, 3, 8, 5, 8]
    r = Rng(KEY)
    xs = list(range(10))
    r.shuffle(xs)
    assert xs == [2, 6, 0, 3, 8, 1, 9, 7, 5, 4]
    assert Rng(KEY).random() == 0.644916136972604


def test_matches_the_written_spec():
    """Rederive the first block from the spec text, not from the code."""
    key16 = hashlib.blake2b(KEY.encode(), digest_size=16).digest()
    block0 = hashlib.blake2b((0).to_bytes(8, "little"), key=key16, digest_size=32).digest()
    block1 = hashlib.blake2b((1).to_bytes(8, "little"), key=key16, digest_size=32).digest()
    words = list(struct.unpack("<4Q", block0)) + list(struct.unpack("<4Q", block1))
    r = Rng(KEY)
    assert [r.u64() for _ in range(8)] == words


def test_below_bounds_and_coverage():
    r = Rng("bounds")
    seen = {r.below(7) for _ in range(500)}
    assert seen == set(range(7))
    assert all(3 <= r.randint(3, 5) <= 5 for _ in range(200))


def test_streams_are_independent_and_reproducible():
    a = [Rng("a").u64() for _ in range(3)]
    assert a == [Rng("a").u64() for _ in range(3)]
    assert Rng("a").u64() != Rng("b").u64()
    assert Rng("a").child("x").key == derive("a", "x")


def test_weighted_respects_zero_weights():
    r = Rng("w")
    assert all(r.weighted([0, 1, 0]) == 1 for _ in range(50))
