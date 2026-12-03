"""Number rendering, checked against an independent parser."""

import pytest

from odtrta import numbers

_SMALL = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_SCALE = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12, "quadrillion": 10**15,
          "quintillion": 10**18, "sextillion": 10**21}


def parse_words(text: str) -> int:
    """Written independently of numbers.words: a tokenizing accumulator."""
    text = text.lower().strip()
    sign = 1
    if text.startswith("minus "):
        sign, text = -1, text[6:]
    total = current = 0
    for tok in text.replace("-", " ").split():
        if tok in _SMALL:
            current += _SMALL[tok]
        elif tok in _TENS:
            current += _TENS[tok]
        elif tok == "hundred":
            current *= 100
        elif tok in _SCALE:
            total += current * _SCALE[tok]
            current = 0
        else:
            raise ValueError(tok)
    return sign * (total + current)


@pytest.mark.parametrize("n", [0, 7, 13, 20, 21, 99, 100, 101, 110, 999, 1000, 1001, 12345,
                               1_000_000, 7_000_042, 999_999_999_999, -58])
def test_words_round_trip(n):
    assert parse_words(numbers.words(n)) == n


def test_words_style():
    assert numbers.words(1234) == "one thousand two hundred thirty-four"
    assert numbers.words(40) == "forty"
    assert " and " not in numbers.words(101)


def test_grouped():
    assert numbers.grouped(1234567) == "1,234,567"
    assert numbers.grouped(999) == "999"
    assert numbers.grouped(-1000) == "-1,000"
    assert int(numbers.grouped(9876543210).replace(",", "")) == 9876543210
