"""Numbers become text one way: through these functions, never through a
locale or a library's default repr. Changing an output here changes
documents, so any change bumps the version of every domain that uses it."""

from __future__ import annotations

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_SCALES = ["", "thousand", "million", "billion", "trillion", "quadrillion", "quintillion", "sextillion"]


def digits(n: int) -> str:
    """Plain decimal digits: 1234567, -42."""
    return str(int(n))


def grouped(n: int) -> str:
    """Digits grouped by thousands with commas: 1,234,567."""
    n = int(n)
    sign = "-" if n < 0 else ""
    s = str(abs(n))
    parts = []
    while len(s) > 3:
        parts.append(s[-3:])
        s = s[:-3]
    parts.append(s)
    return sign + ",".join(reversed(parts))


def _under_thousand(n: int) -> str:
    words = []
    hundreds, rest = divmod(n, 100)
    if hundreds:
        words.append(_ONES[hundreds] + " hundred")
    if rest:
        if rest < 20:
            words.append(_ONES[rest])
        else:
            tens, ones = divmod(rest, 10)
            words.append(_TENS[tens] + ("-" + _ONES[ones] if ones else ""))
    return " ".join(words)


def words(n: int) -> str:
    """American English number words: 1234 -> 'one thousand two hundred
    thirty-four'. No 'and'. Negative numbers start with 'minus'."""
    n = int(n)
    if n == 0:
        return "zero"
    if n < 0:
        return "minus " + words(-n)
    groups = []
    while n:
        n, g = divmod(n, 1000)
        groups.append(g)
    if len(groups) > len(_SCALES):
        raise ValueError("number too large for words()")
    out = []
    for scale, g in reversed(list(zip(_SCALES, groups))):
        if g:
            out.append(_under_thousand(g) + (" " + scale if scale else ""))
    return " ".join(out)


NOTATIONS = {"digits": digits, "grouped": grouped, "words": words}


def render(n: int, notation: str) -> str:
    return NOTATIONS[notation](n)
