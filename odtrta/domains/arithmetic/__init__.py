"""Arithmetic: pairs of integers, lists of them, perfect squares, powers
and arithmetic progressions.

Difficulty is the number of digits (1 to 10): of each operand, of each
term, of a quotient and its divisor, of a square root. Two tasks scale
differently, because their answers grow too fast: a power's base has
ceil(d / 2) digits and is squared at odd levels and cubed at even ones,
and a product's factors share d + k - 1 digits among k of them. The tasks
differ in how learnable they are for a small model, which is what the
first teacher test needs (``next/teacher.md``): comparing is quick, adding
and subtracting with carries is slow, and multiplying, dividing or taking
roots of long numbers without a trace is out of reach.

Answers come from Python integer arithmetic. Bump VERSION whenever any
document this domain builds could change, including its grammar file.
"""

from __future__ import annotations

import math
from pathlib import Path

from odtrta import numbers
from odtrta.core import Domain, Holdout, Scene, Task, View
from odtrta.domains import register
from odtrta.rng import Rng

VERSION = 2


def _number(digits: int, rng: Rng) -> int:
    if digits <= 1:
        return rng.randint(0, 9)
    return rng.randint(10 ** (digits - 1), 10**digits - 1)


def sample_pair(difficulty: int, rng: Rng) -> Scene:
    a = _number(difficulty, rng)
    b = _number(difficulty, rng)
    while b == a:
        b = _number(difficulty, rng)
    return {"a": a, "b": b}


def _factor(digits: int, rng: Rng) -> int:
    """A number of ``digits`` digits that changes a product: never 0 or 1."""
    return rng.randint(2, 9) if digits <= 1 else _number(digits, rng)


def sample_quotient(difficulty: int, rng: Rng) -> Scene:
    """A dividend built as quotient times divisor, so it divides exactly."""
    quotient = _number(difficulty, rng)
    divisor = _factor(difficulty, rng)
    return {"a": quotient * divisor, "b": divisor}


def sample_square(difficulty: int, rng: Rng) -> Scene:
    root = _number(difficulty, rng)
    return {"a": root * root}


def sample_power(difficulty: int, rng: Rng) -> Scene:
    return {"a": _factor((difficulty + 1) // 2, rng), "b": 2 if difficulty % 2 else 3}


def sample_terms(difficulty: int, rng: Rng) -> Scene:
    return {"terms": [_number(difficulty, rng) for _ in range(rng.randint(3, 6))]}


def sample_factors(difficulty: int, rng: Rng) -> Scene:
    k = rng.randint(3, 4)
    total = difficulty + k - 1
    return {"terms": [_factor(total // k + (i < total % k), rng) for i in range(k)]}


def sample_progression(difficulty: int, rng: Rng) -> Scene:
    start = _number(difficulty, rng)
    step = rng.randint(1, 10 ** ((difficulty + 1) // 2) - 1)
    n = rng.randint(3, 5)
    return {"terms": [start + step * i for i in range(n)], "step": step}


class Add(Task):
    name, scene_kind = "add", "pair"

    def slots(self, s):
        return {"a": s["a"], "b": s["b"]}

    def answer(self, s):
        return s["a"] + s["b"]

    def expression(self, s):
        return f"{s['a']} + {s['b']}"


class Sub(Task):
    """The larger minus the smaller, so answers stay non-negative."""

    name, scene_kind = "sub", "pair"

    def slots(self, s):
        return {"a": max(s["a"], s["b"]), "b": min(s["a"], s["b"])}

    def answer(self, s):
        return abs(s["a"] - s["b"])

    def expression(self, s):
        return f"{max(s['a'], s['b'])} - {min(s['a'], s['b'])}"


class Mul(Task):
    name, scene_kind = "mul", "pair"

    def slots(self, s):
        return {"a": s["a"], "b": s["b"]}

    def answer(self, s):
        return s["a"] * s["b"]

    def expression(self, s):
        return f"{s['a']} * {s['b']}"


class Div(Task):
    name, scene_kind = "div", "quotient"

    def slots(self, s):
        return {"a": s["a"], "b": s["b"]}

    def answer(self, s):
        return s["a"] // s["b"]

    def expression(self, s):
        return f"{s['a']} / {s['b']}"


class Sqrt(Task):
    name, scene_kind = "sqrt", "square"

    def slots(self, s):
        return {"a": s["a"]}

    def answer(self, s):
        return math.isqrt(s["a"])

    def expression(self, s):
        return f"sqrt({s['a']})"


class Pow(Task):
    name, scene_kind = "pow", "power"

    def slots(self, s):
        return {"a": s["a"], "b": s["b"]}

    def answer(self, s):
        return s["a"] ** s["b"]

    def expression(self, s):
        return f"{s['a']} ** {s['b']}"


class Sum(Task):
    name, scene_kind = "sum", "terms"

    def slots(self, s):
        return {"terms": s["terms"]}

    def answer(self, s):
        return sum(s["terms"])

    def expression(self, s):
        return " + ".join(str(t) for t in s["terms"])


class Product(Task):
    name, scene_kind = "product", "factors"

    def slots(self, s):
        return {"terms": s["terms"]}

    def answer(self, s):
        return math.prod(s["terms"])

    def expression(self, s):
        return " * ".join(str(t) for t in s["terms"])


class Max(Task):
    name, scene_kind = "max", "pair"

    def slots(self, s):
        return {"a": s["a"], "b": s["b"]}

    def answer(self, s):
        return max(s["a"], s["b"])

    def expression(self, s):
        return f"max({s['a']}, {s['b']})"


class Next(Task):
    name, scene_kind = "next", "progression"

    def slots(self, s):
        return {"terms": s["terms"]}

    def answer(self, s):
        return s["terms"][-1] + s["step"]

    def expression(self, s):
        return f"{s['terms'][-1]} + {s['step']}"


class Notation(View):
    """Numbers in one notation. Lists are joined with commas, or semicolons
    where the numbers themselves contain commas."""

    def __init__(self, name: str):
        self.name = name
        self.sep = "; " if name == "grouped" else ", "

    def render(self, value):
        if isinstance(value, list):
            return self.sep.join(numbers.render(v, self.name) for v in value)
        return numbers.render(value, self.name)


DOMAIN = register(
    Domain(
        name="arithmetic",
        version=VERSION,
        tasks={
            t.name: t
            for t in (Add(), Sub(), Mul(), Div(), Sqrt(), Pow(), Sum(), Product(), Max(), Next())
        },
        views={v: Notation(v) for v in ("digits", "grouped", "words")},
        grammar_path=Path(__file__).with_name("grammar.toml"),
        samplers={
            "pair": sample_pair,
            "quotient": sample_quotient,
            "square": sample_square,
            "power": sample_power,
            "terms": sample_terms,
            "factors": sample_factors,
            "progression": sample_progression,
        },
        holdout=Holdout(framings=("exercise.words", "tool.sentence"), levels=(9, 10)),
    )
)
