"""odtrta's random number generator.

Every document is a pure function of its id, so the way random bits become
values is part of the dataset's definition. Python's `random` and NumPy don't
promise that across versions; this module does. The spec is small enough to
reimplement bit for bit in any language:

- A stream is named by a string key. Its 16-byte BLAKE2b digest keys a
  keyed BLAKE2b-256 hash.
- Block ``i`` of the stream is ``blake2b(i as 8 little-endian bytes,
  key=key16, digest_size=32)``, read as four little-endian unsigned 64-bit
  words. The stream is those words in order.
- ``below(n)`` draws words until one is under ``2**64 - (2**64 % n)``, then
  returns it modulo ``n`` (unbiased rejection).
- ``random()`` is the top 53 bits of one word times ``2**-53``.
- ``shuffle`` is Fisher-Yates from the last index down, using ``below``.
- ``weighted(weights)`` draws one ``random()`` and walks the cumulative sum.

Test vectors are in ``tests/test_rng.py``. Changing anything here changes
every document, so it never changes without a new spec name.
"""

from __future__ import annotations

import hashlib
import struct
from typing import Iterator, MutableSequence, Sequence, TypeVar

T = TypeVar("T")

SPEC = "odtrta-rng-1"
_U64 = 1 << 64


def derive(*parts: object) -> str:
    """Join key parts into one stream key. Parts are rendered with str()."""
    return "|".join(str(p) for p in parts)


def seed64(*parts: object) -> int:
    """A 64-bit integer derived from key parts (the first word of their stream)."""
    return Rng(derive(*parts)).u64()


class Rng:
    """A counter-based stream of 64-bit words, named by a string key."""

    __slots__ = ("key", "_hkey", "_block", "_buf")

    def __init__(self, key: str):
        self.key = key
        self._hkey = hashlib.blake2b(key.encode("utf-8"), digest_size=16).digest()
        self._block = 0
        self._buf: list[int] = []

    def child(self, *parts: object) -> "Rng":
        """An independent stream whose key extends this one's."""
        return Rng(derive(self.key, *parts))

    def _refill(self) -> None:
        digest = hashlib.blake2b(
            self._block.to_bytes(8, "little"), key=self._hkey, digest_size=32
        ).digest()
        self._block += 1
        # Reversed so pop() yields words in stream order.
        self._buf = list(reversed(struct.unpack("<4Q", digest)))

    def u64(self) -> int:
        if not self._buf:
            self._refill()
        return self._buf.pop()

    def words(self) -> Iterator[int]:
        while True:
            yield self.u64()

    def below(self, n: int) -> int:
        """Uniform integer in [0, n)."""
        if n <= 0:
            raise ValueError("below() needs n > 0")
        if n == 1:
            return 0
        if n > _U64:
            raise ValueError("below() supports n up to 2**64")
        limit = _U64 - (_U64 % n)
        while True:
            x = self.u64()
            if x < limit:
                return x % n

    def randint(self, lo: int, hi: int) -> int:
        """Uniform integer in [lo, hi], both ends included."""
        if hi < lo:
            raise ValueError("randint() needs lo <= hi")
        return lo + self.below(hi - lo + 1)

    def random(self) -> float:
        """Uniform float in [0, 1)."""
        return (self.u64() >> 11) * (1.0 / (1 << 53))

    def bernoulli(self, p: float) -> bool:
        return self.random() < p

    def choice(self, seq: Sequence[T]) -> T:
        if not seq:
            raise ValueError("choice() from an empty sequence")
        return seq[self.below(len(seq))]

    def weighted(self, weights: Sequence[float]) -> int:
        """Index drawn with probability proportional to its weight."""
        total = 0.0
        for w in weights:
            if w < 0:
                raise ValueError("weights must be non-negative")
            total += w
        if total <= 0:
            raise ValueError("weights must not all be zero")
        x = self.random() * total
        acc = 0.0
        last = 0
        for i, w in enumerate(weights):
            if w > 0:
                last = i
                acc += w
                if x < acc:
                    return i
        return last

    def shuffle(self, seq: MutableSequence[T]) -> None:
        for i in range(len(seq) - 1, 0, -1):
            j = self.below(i + 1)
            seq[i], seq[j] = seq[j], seq[i]

    def gauss(self) -> float:
        """Standard normal by Box-Muller (uses two words). Teacher use only:
        its float math is not part of the document spec."""
        import math

        u1 = 1.0 - self.random()
        u2 = self.random()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
